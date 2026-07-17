"""B1 delayed-weight-gradient graph tests (TE #1948/#1951/#2376/#2614)."""

import pytest
import torch

from graphed_callables import make_graphed_callables


cuda_only = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


class _DelayedWgradFn(torch.autograd.Function):
    """Linear backward that computes dgrad and stashes wgrad operands."""

    @staticmethod
    def forward(ctx, value, weight, module):
        ctx.save_for_backward(value, weight)
        ctx.module = module
        if module.events is not None:
            module.events.append(f"F{module.tag}")
        return value @ weight.t()

    @staticmethod
    def backward(ctx, grad_output):
        value, weight = ctx.saved_tensors
        ctx.module._wgrad_stash = (value, grad_output)
        if ctx.module.events is not None:
            ctx.module.events.append(f"B{ctx.module.tag}")
        return grad_output @ weight, None, None


class DelayedLinear(torch.nn.Module):
    """Import-free duck-type stand-in for a direct TE delayed-wgrad module."""

    def __init__(self, tag=None, events=None):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(16, 16))
        self.register_buffer("wgrad_buffer", torch.zeros(16, 16))
        self._wgrad_stash = None
        self.wgrad_hook_calls = 0
        self.tag = tag
        self.events = events

    def forward(self, value):
        return _DelayedWgradFn.apply(value, self.weight, self)

    def need_backward_dw(self):
        return self._wgrad_stash is not None

    def backward_dw(self):
        value, grad_output = self._wgrad_stash
        self.wgrad_buffer.copy_(grad_output.t() @ value)
        if self.events is not None:
            self.events.append(f"W{self.tag}")

    def _trigger_wgrad_accumulation_and_reduce_hooks(self):
        self.wgrad_hook_calls += 1


class _FusedGroup:
    def __init__(self, *ops):
        self._basic_ops = ops


class FusedDelayedContainer(torch.nn.Module):
    """Mimic a TE Sequential that calls a BasicOperation through a fuser."""

    def __init__(self):
        super().__init__()
        self.op = DelayedLinear()
        self._module_groups = None

    def forward(self, value):
        self._module_groups = [_FusedGroup(self.op)]
        # Deliberately bypass Module.__call__, as TE's fuser does.
        return self.op.forward(value)


def _delayed_linear(tag=None, events=None):
    torch.manual_seed(1234)
    return DelayedLinear(tag, events).cuda()


def _expected_wgrad(value, scale):
    return torch.full_like(value, scale).t() @ value.detach()


@cuda_only
def test_backward_dw_synthetic_ordered_backbone():
    """The compatibility path uses the same backbone and captures wgrad next."""
    module = _delayed_linear()
    sample = torch.randn(4, 16, device="cuda", requires_grad=True)
    graphed = make_graphed_callables(module, (sample,))

    value = torch.randn(4, 16, device="cuda", requires_grad=True)
    output = graphed(value)
    output.backward(torch.full_like(output, 0.5))
    assert value.grad is not None
    graphed.backward_dw()
    torch.cuda.synchronize()

    assert torch.equal(module.wgrad_buffer, _expected_wgrad(value, 0.5))
    assert module.wgrad_hook_calls == 1


@cuda_only
def test_backward_dw_graph_uses_the_same_explicit_generator_sequence():
    class RandomDelayedLinear(DelayedLinear):
        def __init__(self, generator):
            super().__init__()
            self.generator = generator

        def backward_dw(self):
            random_wgrad = torch.rand(
                self.wgrad_buffer.shape,
                dtype=self.wgrad_buffer.dtype,
                device=self.wgrad_buffer.device,
                generator=self.generator,
            )
            self.wgrad_buffer.copy_(random_wgrad)

    generator = torch.Generator(device="cuda").manual_seed(9191)
    initial_state = generator.get_state().clone()
    torch.manual_seed(1234)
    module = RandomDelayedLinear(generator).cuda()
    sample = torch.randn(4, 16, device="cuda", requires_grad=True)
    graphed = make_graphed_callables(
        module,
        (sample,),
        extra_generators=(generator,),
    )
    assert torch.equal(generator.get_state(), initial_state)

    value = torch.randn(4, 16, device="cuda", requires_grad=True)
    output = graphed(value)
    output.sum().backward()
    graphed.backward_dw()
    torch.cuda.synchronize()

    eager_generator = torch.Generator(device="cuda")
    eager_generator.set_state(initial_state)
    expected_wgrad = torch.rand(
        module.wgrad_buffer.shape,
        dtype=module.wgrad_buffer.dtype,
        device=module.wgrad_buffer.device,
        generator=eager_generator,
    )
    assert torch.equal(module.wgrad_buffer, expected_wgrad)
    assert torch.equal(generator.get_state(), eager_generator.get_state())


@cuda_only
@pytest.mark.parametrize("reuse", (False, True))
def test_backward_dw_half_steps_and_buffer_reuse(reuse):
    """Each microbatch's half-step owns its wgrad graph under reuse too."""
    module = _delayed_linear()
    samples = tuple(
        (torch.randn(4, 16, device="cuda", requires_grad=True),)
        for _ in range(2)
    )
    graphed = make_graphed_callables(
        (module,),
        samples,
        _order=[1, -1, -1.5, 1, -1, -1.5],
        _num_layers_per_chunk=[1],
        _reuse_graph_input_output_buffers=reuse,
    )

    for invocation, scale in zip(graphed, (0.5, 0.25)):
        value = torch.randn(4, 16, device="cuda", requires_grad=True)
        output = invocation(value)
        output.backward(torch.full_like(output, scale))
        invocation.backward_dw()
        torch.cuda.synchronize()
        assert torch.equal(module.wgrad_buffer, _expected_wgrad(value, scale))
    assert module.wgrad_hook_calls == 2


@cuda_only
def test_backward_dw_multi_chunk_mapping():
    modules = (_delayed_linear(), _delayed_linear())
    samples = tuple(
        (torch.randn(4, 16, device="cuda", requires_grad=True),)
        for _ in range(2)
    )
    graphed = make_graphed_callables(
        modules,
        samples,
        _order=[1, 2, -2, -2.5, -1, -1.5],
        _num_layers_per_chunk=[1, 1],
    )

    values = tuple(
        torch.randn(4, 16, device="cuda", requires_grad=True) for _ in range(2)
    )
    outputs = tuple(invocation(value) for invocation, value in zip(graphed, values))
    for index, scale in ((1, 0.25), (0, 0.5)):
        outputs[index].backward(torch.full_like(outputs[index], scale))
        graphed[index].backward_dw()
        torch.cuda.synchronize()
        assert torch.equal(
            modules[index].wgrad_buffer,
            _expected_wgrad(values[index], scale),
        )


@cuda_only
def test_backward_dw_warmup_repeats_complete_fractional_schedule():
    """Each warmup round follows F/F/B/W/B/W, including half-steps."""
    events = []
    modules = (
        _delayed_linear("1", events),
        _delayed_linear("2", events),
    )
    samples = tuple(
        (torch.randn(4, 16, device="cuda", requires_grad=True),)
        for _ in range(2)
    )
    make_graphed_callables(
        modules,
        samples,
        num_warmup_iters=2,
        pre_warmup_hook=lambda: events.append("pre_warmup"),
        post_warmup_hook=lambda: events.append("post_warmup"),
        _order=[1, 2, -2, -2.5, -1, -1.5],
        _num_layers_per_chunk=[1, 1],
    )

    warmup_start = events.index("pre_warmup") + 1
    warmup_end = events.index("post_warmup")
    one_iteration = ["F1", "F2", "B2", "W2", "B1", "W1"]
    assert events[warmup_start:warmup_end] == one_iteration * 2


@cuda_only
def test_fused_container_discovers_hidden_basic_operation():
    module = FusedDelayedContainer().cuda()
    sample = torch.randn(4, 16, device="cuda", requires_grad=True)
    graphed = make_graphed_callables(module, (sample,))

    value = torch.randn_like(sample, requires_grad=True)
    output = graphed(value)
    output.backward(torch.full_like(output, 0.5))
    graphed.backward_dw()
    torch.cuda.synchronize()

    assert torch.equal(module.op.wgrad_buffer, _expected_wgrad(value, 0.5))
    assert module.op.wgrad_hook_calls == 1


@cuda_only
def test_stock_module_backward_dw_is_inert():
    module = torch.nn.Linear(16, 16).cuda()
    sample = torch.randn(4, 16, device="cuda", requires_grad=True)
    graphed = make_graphed_callables(module, (sample,))
    graphed.backward_dw()
    output = graphed(torch.randn_like(sample, requires_grad=True))
    output.sum().backward()


@cuda_only
def test_misordered_half_step_is_rejected():
    sample = ((torch.randn(4, 16, device="cuda", requires_grad=True),),)
    with pytest.raises(ValueError, match="no corresponding"):
        make_graphed_callables(
            (_delayed_linear(),),
            sample,
            _order=[1, -1.5, -1],
            _num_layers_per_chunk=[1],
        )


@cuda_only
def test_missing_half_step_is_rejected():
    sample = ((torch.randn(4, 16, device="cuda", requires_grad=True),),)
    with pytest.raises(ValueError, match="does not match"):
        make_graphed_callables(
            (_delayed_linear(),),
            sample,
            _order=[1, -1],
            _num_layers_per_chunk=[1],
        )


@cuda_only
def test_extra_half_step_is_rejected():
    sample = ((torch.randn(4, 16, device="cuda", requires_grad=True),),)
    with pytest.raises(ValueError, match="no corresponding"):
        make_graphed_callables(
            (_delayed_linear(),),
            sample,
            _order=[1, -1, -1.5, -1.5],
            _num_layers_per_chunk=[1],
        )


@cuda_only
def test_next_same_chunk_backward_before_wgrad_is_rejected():
    module = _delayed_linear()
    samples = tuple(
        (torch.randn(4, 16, device="cuda", requires_grad=True),)
        for _ in range(2)
    )
    with pytest.raises(ValueError, match="before its next backward"):
        make_graphed_callables(
            (module,),
            samples,
            _order=[1, 1, -1, -1, -1.5, -1.5],
            _num_layers_per_chunk=[1],
        )


@cuda_only
@pytest.mark.parametrize("num_warmup_iters", (0, -1))
def test_nonpositive_warmup_protocol_and_fused_container_are_rejected(
    num_warmup_iters,
):
    sample = torch.randn(4, 16, device="cuda", requires_grad=True)
    with pytest.raises(RuntimeError, match="num_warmup_iters >= 1"):
        make_graphed_callables(
            _delayed_linear(),
            (sample,),
            num_warmup_iters=num_warmup_iters,
        )
    with pytest.raises(RuntimeError, match="num_warmup_iters >= 1"):
        make_graphed_callables(
            FusedDelayedContainer().cuda(),
            (sample,),
            num_warmup_iters=num_warmup_iters,
        )


@cuda_only
def test_integer_valued_float_order_is_canonicalized():
    module = torch.nn.Linear(16, 16).cuda()
    samples = tuple(
        (torch.randn(4, 16, device="cuda", requires_grad=True),)
        for _ in range(2)
    )
    graphed = make_graphed_callables(
        (module,), samples, _order=[1.0, -1.0, 1, -1]
    )
    output = graphed[0](torch.randn_like(samples[0][0], requires_grad=True))
    output.sum().backward()
    assert len(graphed) == 2


@cuda_only
def test_reset_releases_wgrad_graph_and_method_shadows_source_module():
    module = _delayed_linear()
    original_backward_dw = module.backward_dw
    sample = torch.randn(4, 16, device="cuda", requires_grad=True)
    graphed = make_graphed_callables(module, (sample,))
    assert graphed is module
    assert graphed.backward_dw is not original_backward_dw
    assert getattr(graphed.backward_dw, "__self__", None) is None

    output = graphed(torch.randn_like(sample, requires_grad=True))
    output.sum().backward()
    graphed.backward_dw()
    graphed.reset()
    graphed.reset()
    with pytest.raises(
        RuntimeError,
        match="This graphed callable has been reset and can no longer be used",
    ):
        graphed.backward_dw()


@cuda_only
def test_official_te_v219_linear_delayed_wgrad_smoke():
    """Run only in the pinned TE image; stock/base environments skip."""
    from graphed_callables._te import require_te

    try:
        te = require_te("B1 official TE delayed-wgrad test")
    except RuntimeError as error:
        pytest.skip(str(error))

    module = te.Linear(
        16,
        16,
        bias=False,
        params_dtype=torch.float32,
        delay_wgrad_compute=True,
    ).cuda()
    sample = torch.randn(4, 16, device="cuda", requires_grad=True)
    graphed = make_graphed_callables(module, (sample,))
    value = torch.randn_like(sample, requires_grad=True)
    output = graphed(value)
    output.sum().backward()
    graphed.backward_dw()
    torch.cuda.synchronize()
    assert value.grad is not None
    assert module.weight.grad is not None

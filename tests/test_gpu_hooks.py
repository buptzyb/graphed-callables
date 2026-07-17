"""C7 GPU tests for simplified capture-time and global warmup hooks."""

from collections import Counter

import pytest
import torch

from graphed_callables import make_graphed_callables

cuda_only = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


class _TaggedLinear(torch.nn.Module):
    def __init__(self, tag, events):
        super().__init__()
        self.tag = tag
        self.events = events
        self.linear = torch.nn.Linear(8, 8)

    def forward(self, tensor):
        self.events.append(("body", self.tag, torch.cuda.is_current_stream_capturing()))
        return self.linear(tensor).relu()


def _hook(kind, expected, events, result=None):
    def hook(original_callable):
        assert original_callable is expected
        events.append((kind, expected.tag, torch.cuda.is_current_stream_capturing()))
        return result

    return hook


@cuda_only
def test_hooks_follow_each_complete_warmup_schedule_and_are_not_replayed():
    events = []
    modules = tuple(_TaggedLinear(tag, events).cuda() for tag in ("a", "b"))
    sample_args = tuple((torch.randn(4, 8, device="cuda", requires_grad=True),) for _ in modules)
    hook_kinds = (
        "forward_pre_hooks",
        "forward_hooks",
        "backward_pre_hooks",
        "backward_hooks",
    )
    capture_time_hooks = [
        {kind: {"marker": _hook(kind, module, events)} for kind in hook_kinds} for module in modules
    ]

    graphed = make_graphed_callables(
        modules,
        sample_args,
        num_warmup_iters=2,
        pre_warmup_hook=lambda: events.append(("pre_warmup", None, False)),
        post_warmup_hook=lambda: events.append(("post_warmup", None, False)),
        capture_time_hooks=capture_time_hooks,
    )

    warmup_end = next(index for index, event in enumerate(events) if event[0] == "post_warmup")
    assert events[0] == ("pre_warmup", None, False)
    one_warmup = [
        ("forward_pre_hooks", "a", False),
        ("body", "a", False),
        ("forward_hooks", "a", False),
        ("forward_pre_hooks", "b", False),
        ("body", "b", False),
        ("forward_hooks", "b", False),
        ("backward_pre_hooks", "b", False),
        ("backward_hooks", "b", False),
        ("backward_pre_hooks", "a", False),
        ("backward_hooks", "a", False),
    ]
    assert events[1:warmup_end] == one_warmup * 2

    one_capture = [
        ("forward_pre_hooks", "a", False),
        ("body", "a", True),
        ("forward_hooks", "a", False),
        ("forward_pre_hooks", "b", False),
        ("body", "b", True),
        ("forward_hooks", "b", False),
        ("backward_pre_hooks", "b", False),
        ("backward_hooks", "b", False),
        ("backward_pre_hooks", "a", False),
        ("backward_hooks", "a", False),
    ]
    assert events[warmup_end + 1 :] == one_capture

    hook_events = [event for event in events if event[0] in hook_kinds]
    assert all(not event[2] for event in hook_events)
    assert Counter((kind, tag) for kind, tag, _ in hook_events) == Counter(
        {(kind, tag): 3 for kind in hook_kinds for tag in ("a", "b")}
    )
    assert sum(event[0] == "pre_warmup" for event in events) == 1
    assert sum(event[0] == "post_warmup" for event in events) == 1

    capture_events = list(events)
    outputs = tuple(
        graphed_module(torch.randn(4, 8, device="cuda", requires_grad=True))
        for graphed_module in graphed
    )
    sum(output.sum() for output in outputs).backward()
    assert events == capture_events


@cuda_only
def test_hooks_preserve_explicit_generator_replay_contract():
    generator = torch.Generator(device="cuda")
    generator.manual_seed(8765)
    initial_state = generator.get_state().clone()
    events = []

    def randomized(value):
        return value * torch.rand(
            value.shape,
            dtype=value.dtype,
            device=value.device,
            generator=generator,
        )

    def hook(kind):
        def callback(original_callable):
            assert original_callable is randomized
            events.append((kind, torch.cuda.is_current_stream_capturing()))

        return callback

    sample = torch.ones(8, 8, device="cuda", requires_grad=True)
    graphed = make_graphed_callables(
        randomized,
        (sample,),
        num_warmup_iters=1,
        extra_generators=(generator,),
        capture_time_hooks=[
            {
                "forward_pre_hooks": {"marker": hook("pre")},
                "forward_hooks": {"marker": hook("post")},
            }
        ],
    )
    assert torch.equal(generator.get_state(), initial_state)
    capture_events = list(events)
    assert capture_events == [
        ("pre", False),
        ("post", False),
        ("pre", False),
        ("post", False),
    ]

    eager_generator = torch.Generator(device="cuda")
    eager_generator.set_state(initial_state)
    expected = torch.ones_like(sample) * torch.rand(
        sample.shape,
        dtype=sample.dtype,
        device=sample.device,
        generator=eager_generator,
    )
    actual = graphed(torch.ones_like(sample)).clone()
    assert torch.equal(actual, expected)
    assert torch.equal(generator.get_state(), eager_generator.get_state())
    assert events == capture_events


@cuda_only
@pytest.mark.parametrize(
    "hook_kind",
    (
        "forward_pre_hooks",
        "forward_hooks",
        "backward_pre_hooks",
        "backward_hooks",
    ),
)
def test_capture_time_hooks_must_return_none(hook_kind):
    events = []
    module = _TaggedLinear("bad", events).cuda()
    x = torch.randn(4, 8, device="cuda", requires_grad=True)
    with pytest.raises(RuntimeError, match=f"{hook_kind} must return None"):
        make_graphed_callables(
            module,
            (x,),
            capture_time_hooks=[{hook_kind: {"bad": _hook(hook_kind, module, events, object())}}],
        )

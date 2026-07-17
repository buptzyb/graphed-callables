"""C8 GPU tests for simplified capture-time hooks and global warmup hooks."""

from collections import Counter

import pytest
import torch

from graphed_callables import make_graphed_callables, set_capture_end


cuda_only = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


class _TaggedLinear(torch.nn.Module):
    def __init__(self, tag, events):
        super().__init__()
        self.tag = tag
        self.events = events
        self.linear = torch.nn.Linear(8, 8)

    def forward(self, tensor):
        self.events.append(
            ("body", self.tag, torch.cuda.is_current_stream_capturing())
        )
        return self.linear(tensor).relu()


def _hook(kind, expected, events, result=None):
    def hook(original_callable):
        assert original_callable is expected
        events.append(
            (kind, expected.tag, torch.cuda.is_current_stream_capturing())
        )
        return result

    return hook


@cuda_only
def test_hooks_follow_callable_mapping_and_are_not_replayed():
    events = []
    modules = tuple(_TaggedLinear(tag, events).cuda() for tag in ("a", "b"))
    sample_args = tuple(
        (torch.randn(4, 8, device="cuda", requires_grad=True),)
        for _ in modules
    )
    hook_kinds = (
        "forward_pre_hooks",
        "forward_hooks",
        "backward_pre_hooks",
        "backward_hooks",
    )
    capture_time_hooks = [
        {
            kind: {"hook": _hook(kind, module, events)}
            for kind in hook_kinds
        }
        for module in modules
    ]

    graphed = make_graphed_callables(
        modules,
        sample_args,
        num_warmup_iters=2,
        pre_warmup_hook=lambda: events.append(("pre_warmup", None, False)),
        post_warmup_hook=lambda: events.append(("post_warmup", None, False)),
        capture_time_hooks=capture_time_hooks,
    )

    assert events[0][0] == "pre_warmup"
    assert sum(event[0] == "pre_warmup" for event in events) == 1
    assert sum(event[0] == "post_warmup" for event in events) == 1
    first_captured_body = next(
        index
        for index, event in enumerate(events)
        if event[0] == "body" and event[2]
    )
    assert next(
        index for index, event in enumerate(events) if event[0] == "post_warmup"
    ) < first_captured_body

    warmup_end = next(
        index for index, event in enumerate(events) if event[0] == "post_warmup"
    )
    warmup_events = events[1:warmup_end]
    one_iteration = [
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
    assert warmup_events == one_iteration * 2

    hook_events = [event for event in events if event[0] in hook_kinds]
    assert all(not event[2] for event in hook_events)
    assert Counter((kind, tag) for kind, tag, _ in hook_events) == Counter(
        {(kind, tag): 3 for kind in hook_kinds for tag in ("a", "b")}
    )

    capture_events = list(events)
    outputs = tuple(
        graphed_module(
            torch.randn(4, 8, device="cuda", requires_grad=True)
        )
        for graphed_module in graphed
    )
    sum(output.sum() for output in outputs).backward()
    assert events == capture_events


@cuda_only
def test_zero_warmup_still_calls_global_boundary_hooks_once():
    events = []
    module = _TaggedLinear("zero", events).cuda()
    x = torch.randn(4, 8, device="cuda", requires_grad=True)
    hooks = {
        kind: {"hook": _hook(kind, module, events)}
        for kind in (
            "forward_pre_hooks",
            "forward_hooks",
            "backward_pre_hooks",
            "backward_hooks",
        )
    }
    make_graphed_callables(
        module,
        (x,),
        num_warmup_iters=0,
        pre_warmup_hook=lambda: events.append(("pre_warmup", None, False)),
        post_warmup_hook=lambda: events.append(("post_warmup", None, False)),
        capture_time_hooks=[hooks],
    )
    assert [event[0] for event in events].count("pre_warmup") == 1
    assert [event[0] for event in events].count("post_warmup") == 1
    assert Counter(event[0] for event in events if event[0] != "body") == Counter(
        {
            "pre_warmup": 1,
            "post_warmup": 1,
            "forward_pre_hooks": 1,
            "forward_hooks": 1,
            "backward_pre_hooks": 1,
            "backward_hooks": 1,
        }
    )


@cuda_only
def test_inference_omits_backward_capture_time_hooks():
    events = []
    modules = tuple(
        _TaggedLinear(tag, events).cuda().eval() for tag in ("a", "b")
    )
    sample_args = tuple(
        (torch.randn(4, 8, device="cuda"),) for _ in modules
    )
    hooks = [
        {
            kind: {"hook": _hook(kind, module, events)}
            for kind in (
                "forward_pre_hooks",
                "forward_hooks",
                "backward_pre_hooks",
                "backward_hooks",
            )
        }
        for module in modules
    ]
    make_graphed_callables(
        modules,
        sample_args,
        num_warmup_iters=2,
        pre_warmup_hook=lambda: events.append(("pre_warmup", None, False)),
        post_warmup_hook=lambda: events.append(("post_warmup", None, False)),
        capture_time_hooks=hooks,
    )
    warmup_end = next(
        index for index, event in enumerate(events) if event[0] == "post_warmup"
    )
    warmup_events = events[1:warmup_end]
    one_iteration = [
        ("forward_pre_hooks", "a", False),
        ("body", "a", False),
        ("forward_hooks", "a", False),
        ("forward_pre_hooks", "b", False),
        ("body", "b", False),
        ("forward_hooks", "b", False),
    ]
    assert warmup_events == one_iteration * 2
    assert not any(event[0].startswith("backward") for event in events)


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
    try:
        with pytest.raises(RuntimeError, match=f"{hook_kind} must return None"):
            make_graphed_callables(
                module,
                (x,),
                capture_time_hooks=[
                    {
                        hook_kind: {
                            "bad": _hook(hook_kind, module, events, object())
                        }
                    }
                ],
            )
    finally:
        # Failed capture setup intentionally leaves the process-wide capture
        # flag set, matching TE. Keep this parametrized test isolated.
        set_capture_end()

"""VGRefine backend construction."""

import inspect

from .wrapper import get_wrapper


def _process_vision_info_compat(process_vision_info):
    parameters = inspect.signature(process_vision_info).parameters
    accepts = "image_patch_size" in parameters or any(
        p.kind is p.VAR_KEYWORD for p in parameters.values()
    )

    def _call(messages, image_patch_size=None, **kwargs):
        if accepts:
            return process_vision_info(
                messages, image_patch_size=image_patch_size, **kwargs
            )
        return process_vision_info(messages, **kwargs)

    return _call


def build_backend():
    from qwen_vl_utils import process_vision_info

    wrapper = get_wrapper()
    return {
        "type": "qwen2_5vl",
        "model": wrapper.model,
        "processor": wrapper.processor,
        "process_vision_info": _process_vision_info_compat(process_vision_info),
        "image_patch_size": getattr(
            wrapper.processor.image_processor, "patch_size", 14
        ),
        "merge_size": getattr(wrapper.processor.image_processor, "merge_size", 2),
    }

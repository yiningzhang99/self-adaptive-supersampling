"""Shared geometry ops (model, Stage 2 adaptation, signal checks). See each module's docstring."""
from .sampling import (accumulate_to_hr, containing_hr_pixel, gather_containing,  # noqa: F401
                       lr_sample_positions, pixel_centers, place_samples)
from .warp import backward_warp, sample_at, upsample_mv  # noqa: F401
from .occlusion import depth_consistent, history_validity  # noqa: F401
from .backtrace import depth_edge_free, project_future, trace_to_past  # noqa: F401

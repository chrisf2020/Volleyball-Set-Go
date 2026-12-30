"""Compatibility launcher for the Volleyball Set Go package."""

from volleyball_set_go.main import main, parse_args
from volleyball_set_go.video_pipeline import (
    analysis_bounds,
    detect_teams_and_colors,
    run_pipeline,
    sampling_plan,
    wide_view,
)


if __name__ == "__main__":
    main()

"""WorldMap splash screen effect."""

from typing import Optional, Any

from ..base_effect import BaseEffect, register_effect


@register_effect("world_map")
class WorldMapEffect(BaseEffect):
    """An ASCII world map with a blinking cursor moving between locations."""

    def __init__(self, parent_widget: Any, **kwargs):
        super().__init__(parent_widget, **kwargs)
        self.width = kwargs.get("width", 80)
        self.height = kwargs.get("height", 24)
        self.map_data = [
            "       ~~~~~      ",
            "  ..   ~~~~~   .. ",
            " ...    ~~~    ... ",
            "........ ... ......",
        ]
        self.locations = [(5, 1), (15, 2), (8, 3)]
        self.cursor_pos_index = 0

    def update(self) -> Optional[str]:
        if self.frame_count % 20 == 0:
            self.cursor_pos_index = (self.cursor_pos_index + 1) % len(self.locations)

        grid = [[" " for _ in range(self.width)] for _ in range(self.height)]
        styles = [[None for _ in range(self.width)] for _ in range(self.height)]

        for y, line in enumerate(self.map_data[: max(0, self.height - 5)]):
            for x, char in enumerate(line[: max(0, self.width - 10)]):
                grid[y + 5][x + 10] = char
                if char == "~":
                    styles[y + 5][x + 10] = "blue"
                else:
                    styles[y + 5][x + 10] = "green"

        cursor_x, cursor_y = self.locations[self.cursor_pos_index]
        if (
            self.frame_count % 10 < 5
            and cursor_y + 5 < self.height
            and cursor_x + 10 < self.width
        ):
            grid[cursor_y + 5][cursor_x + 10] = "X"
            styles[cursor_y + 5][cursor_x + 10] = "bold red"

        self.frame_count += 1
        return self._grid_to_string(grid, styles)

import holoviews as hv
import panel as on
from colorcet.plotting import candy_buttons

# The glasbey colormap is available in colorcet
from tseda import config

from .core import View

hv.extension("bokeh")
on.extension()


# To pick a certain number of discrete colors from the glasbey colormap:
num_colors = 128  # Specify how many categorical colors you want
selected_colors = config.COLORS[:num_colors]


# Create a color picker using the selected colors
# Note that Bokeh doesn't directly support a categorical color picker,
# but you can create a select widget as an analogue
color_picker = on.widgets.Select(
    name="Color Picker", options=list(selected_colors)
)


def color_callback(color):
    print(f"The selected color is: {color}")


color_picker.param.watch(lambda event: color_callback(event.new), "value")


class ColorPickerPage(View):
    key = "color_picker"
    title = "Color Picker"

    def __panel__(self):
        return on.Column(color_picker)

    def sidebar(self):
        return on.Column(candy_buttons("glasbey_hv"))

# import panel as pn
# import param

# from .core import View
# from tseda.widgets.base import WindowedFigure

# class ScratchOptions(param.Parameterized):
#     """Parameter class for scratch page options."""
#     mode = param.Selector(
#         default="default",
#         objects=["default", "option1", "option2"],
#         doc="Mode selection for scratch page."
#     )

# class ScratchView(WindowedFigure, ScratchOptions):
# #class ScratchView(WindowedFigure):
#     """A scratch view for testing and prototyping."""
#     @pn.depends("mode", watch=True)
#     def __panel__(self) -> pn.Column:
#         """Returns the panel layout for the scratch view."""
#         return pn.Column(
#             pn.pane.HTML("<h2>Scratch View</h2>"),
#             pn.pane.Markdown("This is a scratch view for testing purposes."),
#             pn.pane.Markdown(f"Current mode: {self.mode}"),
#         )

    
# class ScratchPage(View, ScratchOptions):
#     key = "scratch"
#     title = "Scratch"

#     sv = param.ClassSelector(class_=ScratchView)

#     def __init__(self, **kwargs):
#         super().__init__(**kwargs)
#         self.sv = ScratchView(
#             datastore=self.datastore,
#             sizing_mode="stretch_width",
#         )
    
#     @pn.depends("sv.mode", watch=True)
#     def __panel__(self) -> pn.Column:
#         """Returns the main content of the page which is retrieved from the
#         `datastore.tsm.ts` attribute.

#         Returns:
#             pn.Column: The layout for the main content area.
#         """
#         return pn.Column(self.sv.mode, self.sv.param.mode, self.sv, pn.pane.HTML("<h1>Scratch Page</h1>"))

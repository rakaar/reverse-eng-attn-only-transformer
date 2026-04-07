

You now have `model_1` in copy_of_starter_notebook.py (an `NNsight`-wrapped model) and `raw_model_1` (the underlying plain `nn.Module`).

The wrapped model still exposes parameters and submodules for direct inspection, while also supporting `NNsight` tracing and interventions.

Your goal is to try and understand how the model works - reverse engineer how a 4 head attention only transformer finds the maximum number among list of 5 numbers.

Good luck!

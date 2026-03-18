import os
import pathlib

# Path to tensorflow __init__.py
tf_path = pathlib.Path(
    r"C:\Users\Pranjal\AppData\Local\Packages\PythonSoftwareFoundation.Python.3.11_qbz5n2kfra8p0\LocalCache\local-packages\Python311\site-packages\tensorflow\__init__.py"
)

print("Patching:", tf_path)

text = tf_path.read_text()

# Replace the problematic line
fixed_text = text.replace(
    "from tensorflow.python.tools import module_util as _module_util",
    "try:\n    from tensorflow.python.tools import module_util as _module_util\nexcept ModuleNotFoundError:\n    _module_util = None"
)

tf_path.write_text(fixed_text)

print("✅ Patch complete. Try running your program again.")

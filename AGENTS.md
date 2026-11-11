## General Coding Style

Lean away from docstrings and comments, instead prefer to keep functions and files concise, with it being clear from glancing over the written code what it's doing.

Always keep import organization under the headers of 
```
# builtin

# external

# internal

```
Include these headers even for files with no imports. But do not include them for `__init__.py` files.
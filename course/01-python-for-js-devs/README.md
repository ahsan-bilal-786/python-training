# Module 01: Python for JavaScript Developers

**Duration**: 3-4 days | **Prerequisites**: Module 00 complete

You already think like a programmer. This module rewires your JavaScript instincts into Python. Every concept is shown side-by-side with the JS equivalent so the mapping is instant.

## Learning Objectives

By the end of this module you will:

- Read and write Python as fluently as you read JavaScript
- Know the key differences in syntax, data types, and conventions
- Understand Python's OOP model vs JavaScript's prototype-based system
- Use Python-specific features that have no JS equivalent (comprehensions, generators, decorators)
- Build a CLI tool using Python's standard library and HTTP requests

## Notebooks

| # | Notebook | What You'll Learn |
|---|----------|-------------------|
| 1 | [01_syntax_bridge.ipynb](./01_syntax_bridge.ipynb) | Variables, types, operators, strings, print vs console.log |
| 2 | [02_data_structures.ipynb](./02_data_structures.ipynb) | Lists, dicts, sets, tuples vs Arrays, Objects, Maps, Sets |
| 3 | [03_control_flow_functions.ipynb](./03_control_flow_functions.ipynb) | if/for/while, functions, *args/**kwargs, lambda vs arrow functions |
| 4 | [04_oop_and_modules.ipynb](./04_oop_and_modules.ipynb) | Classes, inheritance, imports, packages vs ES6 modules |
| 5 | [05_python_superpowers.ipynb](./05_python_superpowers.ipynb) | List comprehensions, generators, decorators, context managers |

## Key Mental Model Shifts

| JavaScript | Python |
|-----------|--------|
| `const`/`let`/`var` | Just assign: `x = 5` |
| `{}` braces for blocks | Indentation (4 spaces) |
| `===` strict equality | `==` (always strict in Python) |
| `null` / `undefined` | `None` (one concept, not two) |
| `Array` | `list` |
| `Object` / `Map` | `dict` |
| Template literals `` `${x}` `` | f-strings `f"{x}"` |
| `npm` / `yarn` | `pip` |
| `package.json` | `requirements.txt` or `pyproject.toml` |
| `node_modules/` | `.venv/` (virtual environment) |
| `import { x } from 'y'` | `from y import x` |
| `() => {}` arrow function | `lambda x: x` (single expression only) |

## Mini-Project

Build a CLI weather tool that fetches data from a public API and displays it nicely in the terminal -- the same kind of thing you'd build with Node.js and `fetch`.

## Next Step

After completing all notebooks and exercises, move on to [Module 02: Data Essentials](../02-data-essentials/).

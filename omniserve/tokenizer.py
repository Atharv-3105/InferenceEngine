import json 
import jinja2 
from jinja2.ext import loopcontrols
from jinja2.sandbox import ImmutableSandboxedEnvironment
from pathlib import Path 
from tokenizers import Tokenizer 

def _token_text(value) -> str | None:
    if isinstance(value, dict):
        return value.get("content")
    return value 

def _raise_exception(message: str):
    raise jinja2.exceptions.TemplateError(message)

def _tojson(value, ensure_ascii = False, indent = None, separ)
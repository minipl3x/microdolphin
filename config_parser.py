import re
import logging
from typing import Any, Dict, List, Optional, Union, Callable
from pathlib import Path

logger = logging.getLogger(__name__)


class LispParser:
    def __init__(self):
        self.pos = 0
        self.text = ""
        self.context = {}

    def parse(self, text: str) -> Dict[str, Any]:
        self.text = text
        self.pos = 0
        self.context = {"models": {}, "ensembles": {}, "profiles": {}, "operations": []}

        while self.pos < len(self.text):
            self._skip_whitespace_and_comments()
            if self.pos >= len(self.text):
                break

            form = self._parse_form()
            if form:
                self._handle_form(form)

        return self.context

    def _parse_form(self) -> Optional[Any]:
        self._skip_whitespace_and_comments()

        if self.pos >= len(self.text):
            return None

        char = self.text[self.pos]

        if char == "(":
            return self._parse_list()
        elif char == "{":
            return self._parse_map()
        elif char == "[":
            return self._parse_vector()
        elif char == '"':
            return self._parse_string()
        else:
            return self._parse_atom()

    def _parse_list(self) -> List[Any]:
        self.pos += 1
        forms = []

        while self.pos < len(self.text):
            self._skip_whitespace_and_comments()
            if self.text[self.pos] == ")":
                self.pos += 1
                break
            forms.append(self._parse_form())

        return forms

    def _parse_map(self) -> Dict[str, Any]:
        self.pos += 1
        result = {}

        while self.pos < len(self.text):
            self._skip_whitespace_and_comments()
            if self.text[self.pos] == "}":
                self.pos += 1
                break

            key = self._parse_form()
            self._skip_whitespace_and_comments()

            value = self._parse_form()
            result[self._normalize_key(key)] = value

        return result

    def _parse_vector(self) -> List[Any]:
        self.pos += 1
        items = []

        while self.pos < len(self.text):
            self._skip_whitespace_and_comments()
            if self.text[self.pos] == "]":
                self.pos += 1
                break
            items.append(self._parse_form())

        return items

    def _parse_string(self) -> str:
        self.pos += 1
        result = ""

        while self.pos < len(self.text):
            char = self.text[self.pos]
            if char == '"':
                self.pos += 1
                break
            elif char == "\\" and self.pos + 1 < len(self.text):
                next_char = self.text[self.pos + 1]
                if next_char == "n":
                    result += "\n"
                elif next_char == "t":
                    result += "\t"
                elif next_char == '"':
                    result += '"'
                elif next_char == "\\":
                    result += "\\"
                else:
                    result += next_char
                self.pos += 2
            else:
                result += char
                self.pos += 1

        return result

    def _parse_atom(self) -> Any:
        start = self.pos

        match = re.match(
            r"(?::[\w\-]+|[\w\-\.\^\:]+|true|false|nil|-?\d+\.?\d*(?:[eE][+-]?\d+)?)",
            self.text[self.pos :],
        )

        if not match:
            raise ValueError(
                f"Invalid atom at position {self.pos}: {self.text[self.pos : self.pos + 10]}"
            )

        atom_text = match.group(0)
        self.pos += len(atom_text)

        if atom_text.startswith(":"):
            return ("keyword", atom_text[1:])
        elif atom_text == "true":
            return True
        elif atom_text == "false":
            return False
        elif atom_text == "nil":
            return None
        elif re.match(r"^-?\d+$", atom_text):
            return int(atom_text)
        elif re.match(r"^-?\d+\.\d+(?:[eE][+-]?\d+)?$", atom_text):
            return float(atom_text)
        else:
            return ("symbol", atom_text)

    def _skip_whitespace_and_comments(self):
        while self.pos < len(self.text):
            char = self.text[self.pos]

            if char in " \t\n\r":
                self.pos += 1
            elif char == ";":
                while self.pos < len(self.text) and self.text[self.pos] != "\n":
                    self.pos += 1
            else:
                break

    def _normalize_key(self, key: Any) -> str:
        if isinstance(key, tuple):
            if key[0] == "keyword":
                key_name = key[1]
            elif key[0] == "symbol":
                key_name = key[1]
            else:
                return str(key)
        else:
            key_name = str(key)
        
        return key_name.replace("_", "-")

    def _handle_form(self, form: Any):
        if not isinstance(form, list) or len(form) < 2:
            return

        command = form[0]
        if isinstance(command, tuple) and command[0] == "symbol":
            command = command[1]

        if command == "defconf":
            self._handle_defconf(form[1:])
        elif command == "defmodel":
            self._handle_defmodel(form[1:])
        elif command == "defensemble":
            self._handle_defensemble(form[1:])
        elif command == "defarch":
            self._handle_defarch(form[1:])
        elif command == "crunch" or command.startswith("."):
            self._handle_crunch(form)

    def _handle_defconf(self, args: List[Any]):
        if not args:
            return

        profile_spec = args[0]
        config_data = args[1] if len(args) > 1 else {}

        profile_name = "default"
        if isinstance(profile_spec, tuple) and profile_spec[0] == "symbol":
            spec_text = profile_spec[1]
            if spec_text.startswith("^profile:"):
                profile_name = spec_text[9:]

        normalized_config = self._normalize_dict(config_data)
        self.context["profiles"][profile_name] = normalized_config

        if profile_name == "dev" or not self.context.get("default_profile"):
            self.context["default_profile"] = profile_name
            self.context.update(normalized_config)

    def _handle_defmodel(self, args: List[Any]):
        if len(args) < 2:
            return

        model_name = self._normalize_key(args[0])
        model_config = self._normalize_dict(args[1])

        self.context["models"][model_name] = model_config

    def _handle_defensemble(self, args: List[Any]):
        if len(args) < 2:
            return

        ensemble_name = self._normalize_key(args[0])
        ensemble_config = self._normalize_dict(args[1])

        self.context["ensembles"][ensemble_name] = ensemble_config

    def _handle_defarch(self, args: List[Any]):
        arch_config = self._normalize_dict(args[0]) if args else {}
        if not self.context.get("architecture"):
            self.context["architecture"] = {}
        self.context["architecture"].update(arch_config)

    def _handle_crunch(self, form: List[Any]):
        if len(form) < 2:
            return

        command = form[0]
        if isinstance(command, tuple) and command[0] == "symbol":
            command = command[1]

        if command == ".crunch":
            if len(form) < 4:
                return
            target_type = form[1]
            target_name = self._normalize_key(form[2])
            options = self._normalize_dict(form[3]) if len(form) > 3 else {}

            if isinstance(target_type, tuple) and target_type[0] == "symbol":
                target_type = target_type[1]

            profile = options.pop("profile", None) or self.context.get(
                "default_profile", "dev"
            )

            self.context["operations"].append(
                {
                    "type": target_type,
                    "name": target_name,
                    "options": options,
                    "profile": profile,
                }
            )
        elif command == ".cot":
            if len(form) < 3:
                return
            cot_type = form[1]
            options = self._normalize_dict(form[2]) if len(form) > 2 else {}

            if isinstance(cot_type, tuple) and cot_type[0] == "symbol":
                cot_type = cot_type[1]

            profile = options.pop("profile", None) or self.context.get(
                "default_profile", "dev"
            )

            self.context["operations"].append(
                {
                    "type": "cot",
                    "name": cot_type,
                    "options": options,
                    "profile": profile,
                }
            )

    def _normalize_dict(self, data: Any) -> Dict[str, Any]:
        if isinstance(data, dict):
            result = {}
            for k, v in data.items():
                key = self._normalize_key(k)
                result[key] = self._normalize_dict(v)
            return result
        elif isinstance(data, list):
            return [self._normalize_dict(item) for item in data]
        elif isinstance(data, tuple):
            if data[0] == "keyword":
                return data[1]
            elif data[0] == "symbol":
                return data[1]
        return data


def load_config_file(file_path: Union[str, Path]) -> Dict[str, Any]:
    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(f"Config file not found: {file_path}")

    with open(file_path, "r") as f:
        text = f.read()

    parser = LispParser()
    config = parser.parse(text)

    logger.info(f"Loaded config from {file_path}")
    logger.debug(f"Config: {config}")

    return config


def config_to_yaml(config: Dict[str, Any]) -> str:
    import yaml

    yaml_config = {}

    for key in ["device", "epochs", "batch_size", "learning_rate", "lora", "quantize"]:
        if key in config:
            yaml_config[key] = config[key]

    if config.get("models"):
        yaml_config["models"] = config["models"]

    if config.get("ensembles"):
        yaml_config["ensembles"] = config["ensembles"]

    return yaml.dump(yaml_config, default_flow_style=False, sort_keys=False)

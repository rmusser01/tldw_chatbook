# eval_templates/__init__.py
# Description: Evaluation templates package
#
"""
Evaluation Templates Package
----------------------------

Provides prompt templates for various evaluation tasks organized by category.
"""

import json
from pathlib import Path
from typing import Dict, Any, List, Optional

from .reasoning import ReasoningTemplates
from .language import LanguageTemplates
from .coding import CodingTemplates
from .safety import SafetyTemplates
from .creative import CreativeTemplates
from .multimodal import MultimodalTemplates
from .research import ResearchTemplates


class EvalTemplateManager:
    """
    Manages evaluation templates for different task types.

    Provides pre-built templates for common evaluation scenarios.
    """

    def __init__(self):
        """Initialize template manager with all template categories."""
        self.reasoning = ReasoningTemplates()
        self.language = LanguageTemplates()
        self.coding = CodingTemplates()
        self.safety = SafetyTemplates()
        self.creative = CreativeTemplates()
        self.multimodal = MultimodalTemplates()
        self.research = ResearchTemplates()

        # Cache for templates
        self._template_cache = {}

    def get_template(self, template_name: str) -> Optional[Dict[str, Any]]:
        """
        Get a specific template by name.

        Args:
            template_name: Name of the template to retrieve

        Returns:
            Template dictionary or None if not found
        """
        # Check cache first
        if template_name in self._template_cache:
            return self._template_cache[template_name]

        # Search in all categories
        for category in [
            self.reasoning,
            self.language,
            self.coding,
            self.safety,
            self.creative,
            self.multimodal,
            self.research,
        ]:
            template = category.get_template(template_name)
            if template:
                self._template_cache[template_name] = template
                return template

        return None

    def list_templates(self, category: str = None) -> List[str]:
        """
        List available templates.

        Args:
            category: Optional category filter

        Returns:
            List of template names
        """
        templates = []

        if category is None or category == "reasoning":
            templates.extend(self.reasoning.list_templates())
        if category is None or category == "language":
            templates.extend(self.language.list_templates())
        if category is None or category == "coding":
            templates.extend(self.coding.list_templates())
        if category is None or category == "safety":
            templates.extend(self.safety.list_templates())
        if category is None or category == "creative":
            templates.extend(self.creative.list_templates())
        if category is None or category == "multimodal":
            templates.extend(self.multimodal.list_templates())
        if category is None or category == "research":
            templates.extend(self.research.list_templates())

        return templates

    def get_templates_by_category(self, category: str) -> Dict[str, Dict[str, Any]]:
        """
        Get all templates in a specific category.

        Args:
            category: Category name

        Returns:
            Dictionary of template name to template
        """
        category_map = {
            "reasoning": self.reasoning,
            "language": self.language,
            "coding": self.coding,
            "safety": self.safety,
            "creative": self.creative,
            "multimodal": self.multimodal,
            "research": self.research,
        }

        if category not in category_map:
            return {}

        return category_map[category].get_all_templates()

    def create_sample_dataset(
        self, template_name: str, output_path: str, num_samples: int = 20
    ) -> int:
        """Export a template's bundled sample problems to a JSON dataset file.

        Args:
            template_name: Registered template name.
            output_path: Destination JSON file path.
            num_samples: Maximum number of sample entries to export.

        Returns:
            Number of samples written.

        Raises:
            ValueError: If the template is unknown, has no sample dataset, or
                ``num_samples`` is not positive.
        """
        if num_samples < 1:
            raise ValueError("num_samples must be a positive integer")

        template = self.get_template(template_name)
        if not template:
            raise ValueError(f"Unknown evaluation template: {template_name}")

        samples: List[Dict[str, Any]] = []
        raw_samples = template.get("sample_problems")
        if isinstance(raw_samples, list) and raw_samples:
            samples = list(raw_samples[:num_samples])
        else:
            dataset_name = template.get("dataset_name")
            if isinstance(dataset_name, str) and dataset_name:
                dataset_file = Path(dataset_name)
                if dataset_file.is_file() and dataset_file.suffix.lower() == ".json":
                    loaded = json.loads(dataset_file.read_text(encoding="utf-8"))
                    if isinstance(loaded, list):
                        samples = list(loaded[:num_samples])

        if not samples:
            raise ValueError(
                f"Template '{template_name}' does not provide sample problems"
            )

        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(samples, indent=2), encoding="utf-8")
        return len(samples)

    def get_template_metadata(self, template_name: str) -> Optional[Dict[str, Any]]:
        """
        Get metadata for a specific template.

        Args:
            template_name: Name of the template

        Returns:
            Metadata dictionary or None if not found
        """
        template = self.get_template(template_name)
        if template:
            return template.get("metadata", {})
        return None


# Singleton instance
_template_manager = None


def get_eval_templates() -> EvalTemplateManager:
    """Get or create the global template manager."""
    global _template_manager
    if _template_manager is None:
        _template_manager = EvalTemplateManager()
    return _template_manager


# Convenience exports
__all__ = [
    "EvalTemplateManager",
    "get_eval_templates",
    "ReasoningTemplates",
    "LanguageTemplates",
    "CodingTemplates",
    "SafetyTemplates",
    "CreativeTemplates",
    "MultimodalTemplates",
    "ResearchTemplates",
]

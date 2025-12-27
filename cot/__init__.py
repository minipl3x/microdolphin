"""
Chain-of-Thought (CoT) Generation Tools

This package provides tools for generating chain-of-thought reasoning examples
in YAML format for training reasoning models.
"""

from .ai_generator import AICoTGenerator
from .web_scraper import WebScraperCoTGenerator

__all__ = ['AICoTGenerator', 'WebScraperCoTGenerator']

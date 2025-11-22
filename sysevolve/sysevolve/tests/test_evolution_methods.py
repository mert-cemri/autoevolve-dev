"""
Test evolution methods functionality
"""

import pytest
from unittest.mock import Mock, MagicMock

from sysevolve.evolution.factory import create_evolution_method, get_supported_methods
from sysevolve.evolution.base_evolution import BaseEvolutionMethod as BaseEvolution
from sysevolve.evolution.none_evolution import NoneEvolutionMethod
from sysevolve.database import Program, SimpleDatabase


def test_evolution_method_factory():
    """Test that the evolution method factory works correctly"""
    config = Mock()
    
    # Test base evolution method
    base_method = create_evolution_method("base", config)
    assert isinstance(base_method, BaseEvolution)
    assert base_method.get_method_name() == "base"
    
    # Test none evolution method
    none_method = create_evolution_method("none", config)
    assert isinstance(none_method, NoneEvolutionMethod)
    assert none_method.get_method_name() == "none"
    
    # Test invalid method
    with pytest.raises(ValueError, match="Unsupported evolution method"):
        create_evolution_method("invalid", config)


def test_get_supported_methods():
    """Test that supported methods are returned correctly"""
    methods = get_supported_methods()
    assert "base" in methods
    assert "none" in methods
    assert len(methods) == 2


def test_base_evolution_method():
    """Test base evolution method behavior"""
    config = Mock()
    method = BaseEvolution(config)
    
    # Mock database and program
    database = Mock(spec=SimpleDatabase)
    database.get_elite_programs.return_value = [
        Program(
            id="test1",
            code="def test(): return 1",
            language="python",
            metrics={"score": 0.8}
        ),
        Program(
            id="test2", 
            code="def test(): return 2",
            language="python",
            metrics={"score": 0.9}
        )
    ]
    
    parent = Program(
        id="parent",
        code="def parent(): return 0",
        language="python",
        metrics={"score": 0.7}
    )
    
    # Test evolution context
    context = method.get_evolution_context(database, parent, 1)
    
    assert "previous_programs" in context
    assert "top_programs" in context
    assert "inspirations" in context
    assert "evolution_history" in context
    
    # Should include elite programs
    assert len(context["top_programs"]) == 2
    assert len(context["inspirations"]) == 2
    assert context["evolution_history"] != ""
    
    # Should include evolution history
    assert method.should_include_evolution_history() is True


def test_none_evolution_method():
    """Test none evolution method behavior"""
    config = Mock()
    method = NoneEvolutionMethod(config)
    
    # Mock database and program
    database = Mock(spec=SimpleDatabase)
    parent = Program(
        id="parent",
        code="def parent(): return 0",
        language="python",
        metrics={"score": 0.7}
    )
    
    # Test evolution context
    context = method.get_evolution_context(database, parent, 1)
    
    assert "previous_programs" in context
    assert "top_programs" in context
    assert "inspirations" in context
    assert "evolution_history" in context
    
    # Should be empty
    assert len(context["previous_programs"]) == 0
    assert len(context["top_programs"]) == 0
    assert len(context["inspirations"]) == 0
    assert context["evolution_history"] == ""
    
    # Should not include evolution history
    assert method.should_include_evolution_history() is False


if __name__ == "__main__":
    pytest.main([__file__])

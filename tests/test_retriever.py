import pytest
from retriever.query_parser import QueryParser

def test_query_parser_colors():
    parser = QueryParser()
    query = "a girl in a red shirt and blue pants"
    parsed = parser.parse(query)
    
    assert parsed['upper_color'] == "red"
    assert parsed['lower_color'] == "blue"
    assert "shirt" in parsed['clothing_items']
    assert "pants" in parsed['clothing_items']

def test_query_parser_context():
    parser = QueryParser()
    query = "professional suit in a modern office"
    parsed = parser.parse(query)
    
    assert "suit" in parsed['clothing_items']
    assert parsed['environment'] == "office"
    assert parsed['style'] == "professional"

def test_query_parser_empty():
    parser = QueryParser()
    parsed = parser.parse("")
    assert parsed['upper_color'] == "unknown"
    assert parsed['environment'] == "unknown"

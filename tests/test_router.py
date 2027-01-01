from app.services.agent import route_question


def test_router_math_goes_to_tool() -> None:
    assert route_question("2 + 3 等于多少") == "tool"


def test_router_url_goes_to_tool() -> None:
    assert route_question("帮我看看 https://example.com") == "tool"


def test_router_greeting_goes_to_chitchat() -> None:
    assert route_question("你好") == "chitchat"


def test_router_knowledge_question_goes_to_kb() -> None:
    assert route_question("A1 的向量库是什么？") == "kb"

from namegen.tokenizer import CharTokenizer


def test_round_trip():
    t = CharTokenizer(["alice", "bob", "charlie"])
    assert t.indices_to_str(t.str_to_indices("alice")) == "alice"


def test_alphabet_starts_with_padding():
    t = CharTokenizer(["abc"])
    assert t.alphabet[0] == '_'


def test_dict_size():
    t = CharTokenizer(["abc"])
    assert t.dict_size() == 4  # _, a, b, c

from dehallucination_sdpo.trie import CatalogTrie, select_states


def test_trie_accepts_only_terminal_eos_and_reports_first_exit():
    trie = CatalogTrie()
    trie.insert([1, 2])
    trie.insert([1, 3, 4])
    eos = 9
    assert set(trie.allowed_next([], eos)) == {1}
    assert set(trie.allowed_next([1], eos)) == {2, 3}
    assert set(trie.allowed_next([1, 2], eos)) == {eos}
    complete = trie.trace([1, 2, eos], eos)
    assert complete.completed_item and not complete.exited
    exit_trace = trie.trace([1, 8, 7], eos)
    assert exit_trace.exited and exit_trace.exit_position == 1
    assert len(exit_trace.states) == 2


def test_state_selection_keeps_exit_boundary():
    trie = CatalogTrie()
    trie.insert([1, 2, 3, 4])
    trace = trie.trace([1, 2, 8], 9)
    states = select_states(trace, "all_alive", max_prefixes=2, ooc_only=True)
    assert states[-1].position == trace.exit_position
    boundary = select_states(trace, "first_exit", max_prefixes=0, ooc_only=True)
    assert len(boundary) == 1 and boundary[0].is_exit_predecessor


def test_pure_above_takes_the_top_action_and_draws_below_it():
    from apai.agents.gto_hu import HeadsUpGtoAgent
    from apai.solvers.gtopen import GTOpenClient

    agent = HeadsUpGtoAgent(GTOpenClient("http://127.0.0.1:9"), pure_above=0.8)
    labels = [("check", None), ("bet", 6)]
    assert all(agent._choose([0.15, 0.85], labels) == 1 for _ in range(50))
    assert agent.last_pure and agent.last_mix == [("check", None, 0.15), ("bet", 6, 0.85)]
    picks = {agent._choose([0.4, 0.6], labels) for _ in range(200)}
    assert picks == {0, 1} and not agent.last_pure
    plain = HeadsUpGtoAgent(GTOpenClient("http://127.0.0.1:9"))
    assert {plain._choose([0.1, 0.9], labels) for _ in range(300)} == {0, 1}

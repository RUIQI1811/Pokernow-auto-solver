"""Live suggestions for a PokerNow table the user opened themselves.

Only for private tables where every player knows. The user opens the table,
passes any human verification, takes the seat and clicks every action; this
package only reads what that seat's screen shows and answers with a
suggestion. It never reads other players' hidden cards, never acts on the
table, never creates tables or accounts, and is off unless explicitly started.

Layers:
- ``pokernow_dom``: turns a page reading into a ``TableSnapshot``.
- ``snapshot``: ``TableSnapshot``, what one screen shows at one moment.
- ``tracker``: turns a stream of snapshots into the hand's public action
  history and an ``Observation`` for the agents.
- ``session``: the loop that asks the agent when it is our turn.
- ``benchmark_agent``: the agent behind the suggestions.
- ``server``: the local HTTP server the userscript talks to.
"""

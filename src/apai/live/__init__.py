"""Live play on a PokerNow table the user opened themselves.

Only for private tables where every player knows a bot is seated. The user
opens the table, passes any human verification and takes the seat; this
package only reads what that seat's screen shows and, when enabled, clicks
that seat's buttons. It never reads other players' hidden cards, never
creates tables or accounts, and is off unless explicitly started.

Layers:
- ``snapshot``: ``TableSnapshot``, what one screen shows at one moment.
- ``tracker``: turns a stream of snapshots into the hand's public action
  history and an ``Observation`` for the agents.
- ``session``: the loop that asks the agent when it is our turn, in
  suggest-only mode (default) or auto mode.
- ``pokernow_dom`` (to come): reads a ``TableSnapshot`` from the page and
  clicks buttons.
"""

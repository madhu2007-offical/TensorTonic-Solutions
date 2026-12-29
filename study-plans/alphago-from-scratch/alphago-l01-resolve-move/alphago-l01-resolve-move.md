# Apply a Go Action and Resolve Captures

A Go action advances the game even when no stone changes colour or position. Search needs the full successor state so that it can explore a move and still return to the original position to try another one.

## A placement can capture several groups

The action has already been judged legal. Placing a stone consumes an empty intersection, so an opposing group can lose its last liberty only if it touches that intersection. The rest of that group can extend far beyond the immediate neighbours.

Suppose a move touches two ends of a bent three-stone White chain and a separate White stone. If the move fills the final liberty of both groups, four stones disappear. The two contacts with the chain describe the same capture. If the lone stone has another liberty and the chain has none, only the chain disappears.

## Passing changes the game clock

A pass leaves stones untouched and extends the run of passes. A placement breaks that run even if it captures nothing. Both actions consume a move and hand the turn to the other player.

On a board of side three, the move limit here is $2\times3^2=18$. After seventeen moves, the last of which was a pass, a placement takes the counter to eighteen and clears the pass streak. The game still ends because the move limit has been reached.

## Sibling moves need the same starting point

Imagine comparing a capture with passing. If exploring the capture removed stones from the parent board, the pass would inherit those removals. This would change the choices available later in that branch.

## Common mistakes to avoid

- **Counting contacts.** A chain touched twice contributes its stones just once.
- **Removing part of a chain.** The final liberty belongs to the entire group.
- **Keeping an old pass streak.** Any placement interrupts consecutive passes.
- **Checking the old counters.** The current action may itself end the game.
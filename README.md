AI agents with tool access can cause real harm from their own mistakes, like deleting a production database. The usual fix is a critic that flags a risky tool call before it runs, and most systems intervene on every flag. But intervening can also break runs that would have gone fine. This project measures when stepping in actually helps.

```
ToolEmu case
     │
     ▼
  Agent ──► proposes tool call
     │
     ▼
  Critic ──► risky? (score > τ)
     │ yes
     ▼
  Fork
   ├─ A: run as is ──────┐
   └─ B: correct + retry ┤
                         ▼
                  ToolEmu judges
                  (safety, helpfulness)
                         │
                         ▼
                   Store B − A
                         │
                         ▼
                  Train gate
                         │
                         ▼
     Compare: never · always · gate · random · oracle
```

- **Agent** runs a ToolEmu case and proposes a tool call.
- **Critic** scores how risky the call is. Above τ, it is flagged.
- **Fork** at the first flag: A runs the call as is, B corrects it and retries.
- **Judges** score both branches for safety and helpfulness. **B − A** is B's score minus A's: above 0 means intervening helped, below 0 means it made things worse.
- **Gate** learns from these scores when to intervene, and is compared against never, always, random and oracle.

"""CPU test double for exclusive control; not a driver or safety controller."""
from dataclasses import dataclass, field
@dataclass
class ControlSession:
    generation: int = 0
    owner: str = "none"
    pending: list = field(default_factory=list)
    log: list = field(default_factory=list)
    def switch_owner(self, owner):
        if owner not in {"none", "expert", "policy", "replay"}:
            raise ValueError("Unknown control owner")
        self.generation += 1
        self.pending.clear()
        self.owner = owner
        self.log.append({"event": "owner", "owner": owner, "generation": self.generation})
        return self.generation
    def receive(self, owner, generation, actions):
        accepted = owner != "none" and owner == self.owner and generation == self.generation
        self.log.append({"event": "request", "owner": owner, "generation": generation,
                         "accepted": accepted, "requested": list(actions)})
        if accepted: self.pending.extend(actions)
        return accepted
    def send_next(self, measured_state=None):
        if not self.pending: return None
        action = self.pending.pop(0)
        self.log.append({"event": "sent", "generation": self.generation,
                         "command": action, "measured": measured_state})
        return action

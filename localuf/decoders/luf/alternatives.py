from localuf.decoders.luf import LUF, MacarNode, Nodes
from localuf.decoders.luf.constants import Stage


class AlternativeMacarNodes(Nodes):
    """Alternative to ``MacarNodes`` with cached syndrome validity.
    
    Extends ``Nodes``.
    Designed to emulate faster than ``MacarNodes`` but empirically not.
    Hence currently unused.
    """

    def __init__(self, luf: LUF) -> None:
        super().__init__(luf)
        self._dc = {v: MacarNode(nodes=self, index=v)
                    for v in luf.CODE.NODES}
        self.valid: bool
        """Whether the syndrome is valid, updated after each presyncing stage."""
        self.reset()

    @property
    def dc(self):
        """Maps node index tuples to Macar node objects."""
        return self._dc

    @property
    def busy(self):
        """Whether any node is busy and the collection is still waiting to advance."""
        return any(node.busy for node in self.dc.values())

    def reset(self):
        self.valid = True
        return super().reset()

    def load(self, syndrome):
        super().load(syndrome)
        self.valid = False

    def update_valid(self):
        """Update ``valid`` attribute. Call after every PRESYNCING stage."""
        self.valid = not any(node.active for node in self.dc.values())

    def advance(self):
        super().advance()
        if self.LUF.CONTROLLER.stage is Stage.PRESYNCING:
            self.update_valid()

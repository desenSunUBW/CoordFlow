"""CoordFlow: each GPU's PCIe link as a time-shared, scheduled resource.

Host transfers (weights, experts, KV cache) register with the process's ``Link`` (``coordflow.link``), which
can give a transfer the link exclusively or pace it into idle gaps. GPU-to-GPU exchanges go through a
``Communicator``: workloads describe fine-grained dependencies, collapse them to ranks
(``RankDeps``: each item crosses to each rank once), and lower them to a ``Plan`` (a G x G byte matrix,
optionally with priorities); a scheduler turns it into rounds; a backend
(copy engine or NCCL) executes them and reports per-source completion.
"""
from .plan import BroadcastPlan, Plan, Step
from .rates import Rates
from .schedule import Schedule, balanced, concurrent, rotation
from .comm import Communicator
from .deps import RankDeps

__all__ = ["Plan", "BroadcastPlan", "Step", "Schedule", "balanced", "concurrent", "rotation", "Communicator",
           "RankDeps", "Rates"]
__version__ = "0.1.0"

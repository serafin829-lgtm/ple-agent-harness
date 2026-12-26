"""WebSocket entry point: one session per task, solved by harness.solve."""

import harness
import taskbridge

if __name__ == "__main__":
    taskbridge.run(harness.solve)

import { AsyncLocalStorage } from "node:async_hooks";
import { FrontendInputTracker, installNodeFrontendInputLookup } from "./input-tracker.js";

const active = new AsyncLocalStorage<FrontendInputTracker>();
installNodeFrontendInputLookup(() => active.getStore());

/** A tracker scope that follows a Node compiler invocation across awaits. */
export class NodeFrontendInputTracker extends FrontendInputTracker {
  run<T>(fn: () => T): T {
    const parent = active.getStore();
    if (parent === undefined || parent === this) return active.run(this, fn);
    return active.run(this, () => {
      const result = fn();
      this.forwardProbesTo(parent);
      return result;
    });
  }
}

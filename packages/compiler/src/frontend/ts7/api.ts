import type { Ts7ConfigData } from "./session-schema.generated.js";
import type { Ts7TimingInfo } from "./session-timing.js";
import type { QueryTransport } from "./query-transport.js";
import { rpcQueryTransport, Ts7RpcClient } from "./rpc-client.js";
import { registerTs7FileSystemCallbacks, type Ts7FileSystem } from "./rpc-filesystem.js";
import { Ts7Session, type Ts7SessionSnapshot, type Ts7Update } from "./session.js";

/** The same session API runs in Node and in the native compiler. Its caller
 * transfers ownership of a connected RPC client or `QueryTransport`; closing
 * the API closes that transport. */
export class Ts7Api {
  private readonly session: Ts7Session;

  constructor(transport: Ts7RpcClient | QueryTransport, fs: Ts7FileSystem, collectTiming = false) {
    const resolved = transport instanceof Ts7RpcClient ? rpcQueryTransport(transport) : transport;
    try {
      const session = new Ts7Session(resolved, collectTiming);
      // Callbacks run inside requests, after initialize chose the protocol.
      if (resolved.registerCallback !== undefined) {
        registerTs7FileSystemCallbacks(resolved.registerCallback, fs, () => session.speaksTs71());
      }
      this.session = session;
    } catch (error) {
      resolved.close?.();
      throw error;
    }
  }

  parseConfigFile(file: string): Ts7ConfigData {
    return this.session.parseConfigFile(file);
  }
  updateSnapshot(params: Ts7Update = {}): Ts7SessionSnapshot {
    return this.session.updateSnapshot(params);
  }
  getTimingInfo(): Ts7TimingInfo {
    return this.session.getTimingInfo();
  }
  close(): void {
    this.session.close();
  }
}

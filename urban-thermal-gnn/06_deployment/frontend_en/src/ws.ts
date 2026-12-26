// Thin client for the app.py FastAPI WebSocket protocol (06_deployment/app.py):
//   Client -> Server: {action:"predict"|"optimize"|"cancel"|"ping", id, data}
//   Server -> Client: {action:"predict_result"|"optimize_progress"|"optimize_result"|"error"|"pong", id, data}

type Pending = {
  resolve: (v: any) => void;
  reject: (e: any) => void;
  onProgress?: (p: any) => void;
};

class SimSocket {
  private ws: WebSocket | null = null;
  private pending = new Map<string, Pending>();
  private queue: string[] = [];
  private connecting = false;

  private url() {
    const proto = location.protocol === "https:" ? "wss:" : "ws:";
    return `${proto}//${location.host}/ws`;
  }

  connect(): Promise<void> {
    if (this.ws && this.ws.readyState === WebSocket.OPEN) return Promise.resolve();
    if (this.connecting) return Promise.resolve();
    this.connecting = true;
    return new Promise((resolve) => {
      const ws = new WebSocket(this.url());
      this.ws = ws;
      ws.onopen = () => {
        this.connecting = false;
        for (const msg of this.queue) ws.send(msg);
        this.queue = [];
        resolve();
      };
      ws.onmessage = (ev) => this.handleMessage(ev);
      ws.onclose = () => {
        this.ws = null;
      };
      ws.onerror = () => {
        this.connecting = false;
      };
    });
  }

  private handleMessage(ev: MessageEvent) {
    let msg: any;
    try {
      msg = JSON.parse(ev.data);
    } catch {
      return;
    }
    const { action, id, data, message } = msg;
    const p = id ? this.pending.get(id) : undefined;

    if (action === "predict_result") {
      p?.resolve(data);
      if (p) this.pending.delete(id);
    } else if (action === "optimize_progress") {
      p?.onProgress?.(data);
    } else if (action === "optimize_result") {
      p?.resolve(data);
      if (p) this.pending.delete(id);
    } else if (action === "optimize_started") {
      // no-op, useful only for logging
    } else if (action === "error") {
      p?.reject(new Error(message || "unknown error"));
      if (p && id) this.pending.delete(id);
    }
  }

  private send(action: string, id: string, data: any) {
    const payload = JSON.stringify({ action, id, data });
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      this.ws.send(payload);
    } else {
      this.queue.push(payload);
      this.connect();
    }
  }

  predict(data: any): Promise<any> {
    const id = crypto.randomUUID();
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.send("predict", id, data);
    });
  }

  optimize(data: any, onProgress: (p: any) => void): { id: string; result: Promise<any> } {
    const id = crypto.randomUUID();
    const result = new Promise<any>((resolve, reject) => {
      this.pending.set(id, { resolve, reject, onProgress });
      this.send("optimize", id, data);
    });
    return { id, result };
  }

  cancel(id: string) {
    this.send("cancel", id, {});
  }
}

export const simSocket = new SimSocket();

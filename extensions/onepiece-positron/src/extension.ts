import * as vscode from "vscode";
import { ChildProcessWithoutNullStreams, spawn } from "child_process";

type WorkspaceNode = {
  id: string;
  name?: string;
  x?: number;
  y?: number;
  is_root?: boolean;
};

type WorkspaceEdge = {
  id: string;
  source_nodes: string[];
  target_node: string;
  label?: string;
  operation_id?: string;
};

type WorkspaceDeclaration = {
  format: "onepiece-dataframe-workbench-v2";
  nodes: WorkspaceNode[];
  edges: WorkspaceEdge[];
};

export function activate(context: vscode.ExtensionContext): void {
  context.subscriptions.push(
    vscode.commands.registerCommand("onepiece.openCanvas", async () => {
      const selected = await vscode.window.showOpenDialog({
        canSelectMany: false,
        filters: { "OnePiece V2 workspace": ["json"] },
      });
      if (!selected?.length) return;
      const bytes = await vscode.workspace.fs.readFile(selected[0]);
      const declaration = JSON.parse(
        new TextDecoder().decode(bytes),
      ) as WorkspaceDeclaration;
      if (declaration.format !== "onepiece-dataframe-workbench-v2") {
        throw new Error("The selected file is not a OnePiece V2 workspace");
      }
      const panel = vscode.window.createWebviewPanel(
        "onepiece.workflowCanvas",
        "OnePiece Workflow",
        vscode.ViewColumn.Active,
        { enableScripts: true, retainContextWhenHidden: true },
      );
      panel.webview.html = canvasHtml(panel.webview, declaration);
      const bridge = new PythonBridge(selected[0].fsPath);
      panel.onDidDispose(() => bridge.dispose());
      panel.webview.onDidReceiveMessage(async (message) => {
        if (message?.type !== "schema") return;
        try {
          const result = await bridge.call("schema", { node_id: message.nodeId });
          panel.webview.postMessage({ type: "schema", nodeId: message.nodeId, result });
        } catch (error) {
          panel.webview.postMessage({ type: "error", message: String(error) });
        }
      });
    }),
  );
}

function canvasHtml(
  webview: vscode.Webview,
  declaration: WorkspaceDeclaration,
): string {
  const nonce = Math.random().toString(36).slice(2);
  const payload = JSON.stringify(declaration).replaceAll("<", "\\u003c");
  return `<!doctype html>
<html><head><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src ${webview.cspSource} 'unsafe-inline'; script-src 'nonce-${nonce}'">
<style>
html,body,#canvas{height:100%;margin:0;overflow:hidden;background:var(--vscode-editor-background);color:var(--vscode-editor-foreground)}
#viewport{position:absolute;inset:0 280px 0 0;overflow:hidden}#canvas{position:relative;transform-origin:0 0}.node{position:absolute;width:190px;padding:12px;border:1px solid var(--vscode-panel-border);border-radius:8px;background:var(--vscode-sideBar-background);cursor:grab;user-select:none}.root{border-color:var(--vscode-charts-blue)}svg{position:absolute;inset:0;overflow:visible;pointer-events:none}#inspector{position:absolute;right:0;top:0;bottom:0;width:255px;padding:12px;overflow:auto;border-left:1px solid var(--vscode-panel-border);background:var(--vscode-sideBar-background)}
</style></head><body><div id="viewport"><div id="canvas"><svg id="edges"></svg></div></div><aside id="inspector">Select a node to load its schema.</aside>
<script nonce="${nonce}">
const vscode=acquireVsCodeApi();const graph=${payload};const canvas=document.getElementById('canvas');const svg=document.getElementById('edges');const inspector=document.getElementById('inspector');let scale=1,tx=0,ty=0;
const positions=new Map();graph.nodes.forEach((n,i)=>{positions.set(n.id,{x:n.x||80+(i%5)*230,y:n.y||70+Math.floor(i/5)*140});const el=document.createElement('div');el.className='node '+(n.is_root?'root':'');el.dataset.id=n.id;el.innerHTML='<strong>'+escapeHtml(n.name||n.id)+'</strong><br><small>'+escapeHtml(n.id)+'</small>';el.addEventListener('click',()=>{inspector.textContent='Loading schema…';vscode.postMessage({type:'schema',nodeId:n.id})});canvas.appendChild(el);});
function escapeHtml(v){const d=document.createElement('div');d.textContent=v;return d.innerHTML}function render(){canvas.style.transform='translate('+tx+'px,'+ty+'px) scale('+scale+')';document.querySelectorAll('.node').forEach(el=>{const p=positions.get(el.dataset.id);el.style.left=p.x+'px';el.style.top=p.y+'px'});svg.innerHTML='';graph.edges.forEach(e=>{e.source_nodes.forEach(s=>{const a=positions.get(s),b=positions.get(e.target_node);if(!a||!b)return;const line=document.createElementNS('http://www.w3.org/2000/svg','line');line.setAttribute('x1',a.x+190);line.setAttribute('y1',a.y+30);line.setAttribute('x2',b.x);line.setAttribute('y2',b.y+30);line.setAttribute('stroke','var(--vscode-panel-border)');svg.appendChild(line)})})}render();
let pan=null;document.body.addEventListener('pointerdown',e=>{if(e.target===canvas||e.target===svg)pan={x:e.clientX,y:e.clientY,tx,ty}});document.body.addEventListener('pointermove',e=>{if(!pan)return;tx=pan.tx+e.clientX-pan.x;ty=pan.ty+e.clientY-pan.y;render()});document.body.addEventListener('pointerup',()=>pan=null);document.body.addEventListener('wheel',e=>{e.preventDefault();if(e.ctrlKey||e.metaKey){const old=scale;scale=Math.max(.2,Math.min(2.5,scale*Math.exp(-e.deltaY*.002)));tx=e.clientX-(e.clientX-tx)*scale/old;ty=e.clientY-(e.clientY-ty)*scale/old}else{tx-=e.deltaX;ty-=e.deltaY}render()},{passive:false});
window.addEventListener('message',event=>{const m=event.data;if(m.type==='error'){inspector.textContent=m.message;return}if(m.type==='schema'){if(!m.result){inspector.textContent='No display materialization. Run this node in Studio first.';return}inspector.innerHTML='<h3>'+escapeHtml(m.nodeId)+'</h3><p>'+m.result.row_count.toLocaleString()+' rows</p>'+m.result.columns.map(c=>'<div><strong>'+escapeHtml(c.name)+'</strong><br><small>'+escapeHtml(c.dtype)+'</small></div>').join('')}});
</script></body></html>`;
}

class PythonBridge {
  private process: ChildProcessWithoutNullStreams;
  private nextId = 1;
  private pending = new Map<number, { resolve: (value: unknown) => void; reject: (error: Error) => void }>();
  private buffer = "";
  constructor(workspace: string) {
    this.process = spawn("python", ["-m", "onepiece.workbench_v2.rpc", workspace]);
    this.process.stdout.on("data", chunk => { this.buffer += chunk.toString(); let newline; while ((newline = this.buffer.indexOf("\n")) >= 0) { const line = this.buffer.slice(0, newline); this.buffer = this.buffer.slice(newline + 1); if (line) this.receive(JSON.parse(line)); } });
    this.process.on("exit", code => { for (const item of this.pending.values()) item.reject(new Error(`OnePiece backend exited (${code})`)); this.pending.clear(); });
  }
  call(method: string, params: object): Promise<unknown> { const id = this.nextId++; this.process.stdin.write(JSON.stringify({ id, method, params }) + "\n"); return new Promise((resolve, reject) => this.pending.set(id, { resolve, reject })); }
  private receive(message: { id: number; result?: unknown; error?: string }): void { const item = this.pending.get(message.id); if (!item) return; this.pending.delete(message.id); message.error ? item.reject(new Error(message.error)) : item.resolve(message.result); }
  dispose(): void { this.process.kill(); }
}

export function deactivate(): void {}

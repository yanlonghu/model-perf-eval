// Pinned Pyodide includes CPython and its standard library.
const runtimeURL = new URL('./vendor/pyodide-314.0.8/', import.meta.url).href;
let ready;

async function loadEngine() {
  const [runtime, response]=await Promise.all([
    import(runtimeURL+'pyodide.mjs'), fetch(new URL('./engine.json',import.meta.url))
  ]);
  if(!response.ok)throw Error('网页预测引擎文件加载失败。');
  const [py, files]=await Promise.all([runtime.loadPyodide({indexURL:runtimeURL}),response.json()]);
  for(const [name,source] of Object.entries(files)){
    const path='/workbench/'+name;
    py.FS.mkdirTree(path.slice(0,path.lastIndexOf('/')));
    py.FS.writeFile(path,source,{encoding:'utf8'});
  }
  return py.runPython(`
import sys, json
sys.path.insert(0, "/workbench")
from perf_eval.browser_api import handle_request

def browser_request(route, body):
    try:
        result = handle_request(route, body)
        return json.dumps({"result": result}, ensure_ascii=False, allow_nan=False)
    except (ValueError, RecursionError) as error:
        return json.dumps({"error": str(error)}, ensure_ascii=False)

browser_request
`);
}

self.onmessage=async ({data})=>{
  try {
    if(!ready)ready=loadEngine().catch(error=>{ready=null;throw error;});
    const calculate=await ready;
    self.postMessage({id:data.id,...JSON.parse(calculate(data.route,data.body))});
  }catch(error){
    console.error(error);
    self.postMessage({id:data.id,error:'浏览器计算引擎未能加载，请刷新页面后重试。'});
  }
};

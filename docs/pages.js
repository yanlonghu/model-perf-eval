'use strict';
// Static metadata is immediately available. Predictions run in an isolated worker.
(() => {
  let worker, nextId=0;
  const pending=new Map();
  function startWorker() {
    const w=new Worker(new URL('./worker.mjs', document.baseURI), {type:'module'});
    w.onmessage=({data})=>{
      const waiter=pending.get(data.id);
      if(!waiter)return;
      pending.delete(data.id);
      if(data.error)waiter.reject(Error(data.error));
      else waiter.resolve(data.result);
    };
    w.onerror=()=>{
      for(const {reject} of pending.values())reject(Error('浏览器计算引擎加载失败，请检查网络后重试。'));
      pending.clear();
      w.terminate();
      worker=null;
    };
    return w;
  }
  window.pagesRequest=async (route,body)=>{
    if(body===undefined){
      const file={'/api/optimizer':'catalog.json','/api/examples':'examples.json'}[route];
      if(!file)throw Error('未知的评估请求。');
      const response=await fetch(new URL(file,document.baseURI));
      if(!response.ok)throw Error('评估配置加载失败，请刷新后重试。');
      return response.json();
    }
    if(!worker)worker=startWorker();
    const id=++nextId;
    return new Promise((resolve,reject)=>{
      pending.set(id,{resolve,reject});
      worker.postMessage({id,route,body});
    });
  };
})();

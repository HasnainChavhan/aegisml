"use strict";
const byId=id=>document.getElementById(id);
const formatted=value=>typeof value==="number"&&Number.isFinite(value)?value.toFixed(3):"—";
async function loadModel(){
 try{
  const responses=await Promise.all([fetch("/health"),fetch("/model/info")]);
  if(responses.some(r=>!r.ok))throw Error("Model metadata unavailable");
  const [health,info]=await Promise.all(responses.map(r=>r.json()));
  byId("health").textContent=health.model_loaded?"Model ready":"Model not loaded";
  byId("auc").textContent=formatted(info.metrics.auc_roc);
  byId("f1").textContent=formatted(info.metrics.f1??info.metrics.f1_score);
  byId("accuracy").textContent=formatted(info.metrics.accuracy);
  byId("training").textContent=info.training_samples?info.training_samples.toLocaleString():"—";
  byId("run").disabled=!health.model_loaded;
 } catch {byId("health").textContent="Model unavailable";byId("run").disabled=true;}
}
const form=byId("predict");
form.addEventListener("submit",async event=>{
 event.preventDefault();byId("run").disabled=true;byId("run").textContent="Running…";byId("score-block").hidden=true;byId("result").textContent="Processing fictional profile…";
 const f=Object.fromEntries(new FormData(form));
 const payload={...f,tenure:Number(f.tenure),monthly_charges:Number(f.monthly_charges),total_charges:Number(f.total_charges),online_security:"No",payment_method:"Electronic check",senior_citizen:0,partner:"No",dependents:"No"};
 try{
  const response=await fetch("/predict",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(payload)});
  if(!response.ok)throw Error("Inference failed. Check the profile and retry.");
  const d=await response.json();
  if(!Number.isFinite(d.churn_probability)||d.churn_probability<0||d.churn_probability>1)throw Error("Invalid model response");
  const pct=Math.round(d.churn_probability*1000)/10;
  byId("result").textContent="Inference complete";byId("score").textContent=pct.toFixed(1)+"%";byId("bar").style.width=pct+"%";byId("meter").setAttribute("aria-valuenow",String(pct));
  byId("risk").textContent=d.risk_level;byId("latency").textContent=d.processing_time_ms+" ms";byId("version").textContent=d.model_version;byId("score-block").hidden=false;
 } catch(error){byId("result").textContent=error.message;}
 finally{byId("run").disabled=false;byId("run").textContent="Run model inference";}
});
form.addEventListener("reset",()=>{byId("score-block").hidden=true;byId("result").textContent="Run inference to view a churn score.";});
loadModel();

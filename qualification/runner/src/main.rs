use nam_rs::{Model,NamModel};
use serde_json::{json,Value};
use std::{alloc::{GlobalAlloc,Layout,System},sync::atomic::{AtomicBool,AtomicUsize,Ordering},time::Instant};
struct Counting;
static TRACK:AtomicBool=AtomicBool::new(false);
static ALLOC:AtomicUsize=AtomicUsize::new(0);
static FREE:AtomicUsize=AtomicUsize::new(0);
static LIVE:AtomicUsize=AtomicUsize::new(0);
unsafe impl GlobalAlloc for Counting {
 unsafe fn alloc(&self,l:Layout)->*mut u8{let p=System.alloc(l); if !p.is_null(){LIVE.fetch_add(l.size(),Ordering::Relaxed);if TRACK.load(Ordering::Relaxed){ALLOC.fetch_add(1,Ordering::Relaxed);}} p}
 unsafe fn dealloc(&self,p:*mut u8,l:Layout){LIVE.fetch_sub(l.size(),Ordering::Relaxed);if TRACK.load(Ordering::Relaxed){FREE.fetch_add(1,Ordering::Relaxed);}System.dealloc(p,l)}
 unsafe fn realloc(&self,p:*mut u8,l:Layout,n:usize)->*mut u8{let r=System.realloc(p,l,n);if !r.is_null(){LIVE.fetch_sub(l.size(),Ordering::Relaxed);LIVE.fetch_add(n,Ordering::Relaxed);if TRACK.load(Ordering::Relaxed){ALLOC.fetch_add(1,Ordering::Relaxed);FREE.fetch_add(1,Ordering::Relaxed);}} r}
 unsafe fn alloc_zeroed(&self,l:Layout)->*mut u8{let p=System.alloc_zeroed(l);if !p.is_null(){LIVE.fetch_add(l.size(),Ordering::Relaxed);if TRACK.load(Ordering::Relaxed){ALLOC.fetch_add(1,Ordering::Relaxed);}}p}
}
#[global_allocator]static GLOBAL:Counting=Counting;
fn start(){ALLOC.store(0,Ordering::Relaxed);FREE.store(0,Ordering::Relaxed);TRACK.store(true,Ordering::Relaxed);}
fn stop()->(usize,usize){TRACK.store(false,Ordering::Relaxed);(ALLOC.load(Ordering::Relaxed),FREE.load(Ordering::Relaxed))}
fn select(m:&mut Model,w:usize){if let Some(s)=m.as_slimmable_mut(){s.select(w);}}
fn run(m:&mut Model,io:&mut[f32],schedule:&[usize]){let mut off=0;let mut k=0;while off<io.len(){let n=schedule[k%schedule.len()].min(io.len()-off);if n==0{m.process_buffer(&mut[]);}else{m.process_buffer(&mut io[off..off+n]);off+=n;}k+=1;}}
fn warm(m:&mut Model,n:usize){let mut b=[0f32;256];let mut left=n;while left>0{let k=left.min(256);b.fill(0.);m.process_buffer(&mut b[..k]);left-=k;}}
fn metrics(a:&[f32],b:&[f32])->Value{let finite=a.iter().chain(b).all(|x|x.is_finite());if !finite{return json!({"finite":false,"pass":false});}let max=a.iter().zip(b).map(|(x,y)|(*x as f64-*y as f64).abs()).fold(0.,f64::max);let rms=(a.iter().zip(b).map(|(x,y)|(*x as f64-*y as f64).powi(2)).sum::<f64>()/a.len().max(1) as f64).sqrt();json!({"finite":true,"max_abs":max,"rms":rms,"pass":max<=1e-5})}
fn probe(rate:f64)->Vec<f32>{let mut s=0x71a6db5u32;let mut p=Vec::new();for level in [0.01,0.1,0.4]{for kind in 0..5{for i in 0..257{let t=i as f64/rate;s^=s<<13;s^=s>>17;s^=s<<5;let x=match kind{0=>0.,1=>if i==0{level}else{0.},2=>level*(std::f64::consts::TAU*997.*t).sin(),3=>level*0.5*((std::f64::consts::TAU*83.*t).sin()+(std::f64::consts::TAU*1973.*t).sin()),_=>level*(s as f64/u32::MAX as f64*2.-1.)};p.push(x as f32);}}}p.extend(vec![0.;2049]);p}
fn write_f32(path:&str,b:&[f32]){let mut raw=Vec::with_capacity(b.len()*4);for x in b{raw.extend(x.to_le_bytes());}std::fs::write(path,raw).unwrap();}
fn read_f32(path:&str)->Vec<f32>{let b=std::fs::read(path).unwrap();assert_eq!(b.len()%4,0);b.chunks_exact(4).map(|c|f32::from_le_bytes(c.try_into().unwrap())).collect()}
fn check(path:&str,out:&str)->Value{
 let nam=match NamModel::from_file(path){Ok(n)=>n,Err(e)=>return json!({"load":"failed","reason":e.to_string(),"widths":[]})};
 let t=Instant::now();let before=LIVE.load(Ordering::Relaxed);
 let mut m=match Model::from_nam(&nam){Ok(m)=>m,Err(e)=>return json!({"load":"failed","reason":e.to_string(),"widths":[]})};
 let heap=LIVE.load(Ordering::Relaxed).saturating_sub(before);let construct_us=t.elapsed().as_secs_f64()*1e6;
 let raw:Value=serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
 let count=m.as_slimmable().map_or(1,|s|s.len());let input=probe(nam.expected_sample_rate());write_f32(&format!("{out}/input.f32"),&input);
 let mut rows=Vec::new();
 for w in 0..count{
  select(&mut m,w);m.reset();let rf=m.receptive_field();let warmup=rf.max(8192);assert!(warmup<262144);
  warm(&mut m,warmup);let mut base=input.clone();start();run(&mut m,&mut base,&[256]);let operations=stop();write_f32(&format!("{out}/width-{w}.f32"),&base);
  let mut parts=Vec::new();let mut max_ops=operations;
  for schedule in [vec![1],vec![16],vec![64],vec![127],vec![256],vec![512],vec![1024],vec![1537],vec![0,13,1025,2,127,64]]{
   let mut b=input.clone();m.reset();warm(&mut m,warmup);start();run(&mut m,&mut b,&schedule);let ops=stop();max_ops.0=max_ops.0.max(ops.0);max_ops.1=max_ops.1.max(ops.1);parts.push(json!({"schedule":schedule,"comparison":metrics(&base,&b),"heap_ops":ops}));
  }
  m.reset();warm(&mut m,warmup);let mut sample=input.clone();start();for x in &mut sample{*x=m.process_sample(*x);}let ops=stop();max_ops.0=max_ops.0.max(ops.0);max_ops.1=max_ops.1.max(ops.1);
  let mut other=Model::from_nam(&nam).unwrap();select(&mut other,w);warm(&mut other,warmup);let mut fresh=input.clone();
  let mut dirt=input.clone();run(&mut m,&mut dirt,&[127]);run(&mut other,&mut fresh,&[256]);
  let child=if count>1{NamModel::from_json_str(&raw["config"]["submodels"][w]["model"].to_string()).unwrap()}else{nam.clone()};
  let mut standalone=Model::from_nam(&child).unwrap();warm(&mut standalone,warmup);let mut solo=input.clone();run(&mut standalone,&mut solo,&[256]);
  m.reset();warm(&mut m,warmup);let split=1031;let mut prefix=input[..split].to_vec();run(&mut m,&mut prefix,&[127]);
  let mut control=Model::from_nam(&nam).unwrap();select(&mut control,w);warm(&mut control,warmup);let mut pre2=input[..split].to_vec();run(&mut control,&mut pre2,&[127]);
  if count>1{select(&mut m,(w+1)%count);let mut d=vec![0.3;513];run(&mut m,&mut d,&[16]);select(&mut m,w);}
  let mut continuation=input[split..].to_vec();let mut expected=continuation.clone();run(&mut m,&mut continuation,&[64]);run(&mut control,&mut expected,&[64]);
  let mut after_reset=input.clone();start();m.reset();let reset_ops=stop();warm(&mut m,warmup);run(&mut m,&mut after_reset,&[256]);
  // Compare BEFORE any silence warmup: otherwise warmup can flush stale history and hide a broken reset.
  for dirty_width in 0..count{select(&mut m,dirty_width);let mut d=input.clone();run(&mut m,&mut d,&[127]);}
  start();m.reset();let cold_reset_ops=stop();select(&mut m,w);
  let mut cold_after_reset=input.clone();run(&mut m,&mut cold_after_reset,&[127]);
  let mut cold_model=Model::from_nam(&nam).unwrap();select(&mut cold_model,w);let mut cold_fresh=input.clone();run(&mut cold_model,&mut cold_fresh,&[127]);
  write_f32(&format!("{out}/width-{w}-cold-reset.f32"),&cold_after_reset);write_f32(&format!("{out}/width-{w}-cold-fresh.f32"),&cold_fresh);
  let mut dial_checks=Vec::new();
  if count>1{for i in 0..count{let v=if i==0{0.}else{raw["config"]["submodels"][i-1]["max_value"].as_f64().unwrap() as f32};start();m.as_slimmable_mut().unwrap().set_slim_size(v);let ops=stop();dial_checks.push(json!({"dial_value":v,"expected_index":i,"actual_index":m.as_slimmable().unwrap().active_index(),"heap_operations":ops}));}select(&mut m,w);}
  rows.push(json!({"width_index":w,"load":"passed","sample_rate":child.expected_sample_rate(),"receptive_field":rf,"warmup_samples":warmup,"output_finite":base.iter().all(|x|x.is_finite()),"partitions":parts,"sample_api":metrics(&base,&sample),"fresh_vs_reset_replay":metrics(&base,&fresh),"repeated_reset_replay":metrics(&base,&after_reset),"cold_reset_dirty_all_widths_vs_fresh":metrics(&cold_after_reset,&cold_fresh),"cold_reset_heap_operations":cold_reset_ops,"dial_selection":dial_checks,"independent_state":metrics(&base,&fresh),"container_vs_child":metrics(&base,&solo),"width_switch_retains_inactive_history":metrics(&continuation,&expected),"processing_heap_operations_max":max_ops,"reset_heap_operations":reset_ops,"tail_peak_last_512":base.iter().rev().take(512).map(|x|x.abs()).fold(0f32,f32::max)}));
 }
 json!({"load":"passed","container_width_count":count,"construct_us":construct_us,"container_live_heap_bytes":heap,"probe_samples":input.len(),"widths":rows})
}
fn render(args:&[String]){let nam=NamModel::from_file(&args[2]).unwrap();let mut m=Model::from_nam(&nam).unwrap();select(&mut m,args[3].parse().unwrap());let mut b=read_f32(&args[4]);warm(&mut m,args[7].parse().unwrap());run(&mut m,&mut b,&[args[6].parse().unwrap()]);assert!(b.iter().all(|x|x.is_finite()));write_f32(&args[5],&b);}
fn bench(args:&[String])->Value{let nam=NamModel::from_file(&args[2]).unwrap();let t=Instant::now();let before=LIVE.load(Ordering::Relaxed);let mut m=Model::from_nam(&nam).unwrap();let heap=LIVE.load(Ordering::Relaxed)-before;let construction_us=t.elapsed().as_secs_f64()*1e6;select(&mut m,args[3].parse().unwrap());warm(&mut m,m_rf(&nam));let mut rows=Vec::new();for n in [16,32,64,127,256,512,1024]{let input:Vec<f32>=(0..n).map(|i|0.1*(i as f32*0.03).sin()).collect();let mut io=input.clone();let mut times=vec![0f64;300];for _ in 0..30{io.copy_from_slice(&input);m.process_buffer(&mut io);}start();for x in &mut times{io.copy_from_slice(&input);let t=Instant::now();m.process_buffer(&mut io);*x=t.elapsed().as_secs_f64()*1e6;}let ops=stop();times.sort_by(f64::total_cmp);let deadline=n as f64/nam.expected_sample_rate()*1e6;rows.push(json!({"block":n,"runs":times.len(),"mean_us":times.iter().sum::<f64>()/times.len() as f64,"p95_us":times[284],"p99_us":times[296],"max_us":times[299],"deadline_us":deadline,"deadline_exceedances":times.iter().filter(|&&x|x>deadline).count(),"heap_operations":ops,"sorted_us":times}));}json!({"construct_us":construction_us,"container_live_heap_bytes":heap,"timings":rows})}
fn m_rf(n:&NamModel)->usize{let m=Model::from_nam(n).unwrap();m.receptive_field().max(8192)}
fn main(){let args:Vec<String>=std::env::args().collect();let result=std::panic::catch_unwind(||match args[1].as_str(){"check"=>{std::fs::create_dir_all(&args[3]).unwrap();let r=check(&args[2],&args[3]);std::fs::write(format!("{}/result.json",args[3]),serde_json::to_string_pretty(&r).unwrap()).unwrap();r},"render"=>{render(&args);json!({"render":"passed"})},"bench"=>bench(&args),_=>panic!("unknown command")});match result{Ok(r)=>println!("{}",r),Err(_)=>{println!("{}",json!({"load":"panic","widths":[]}));std::process::exit(4);}}}

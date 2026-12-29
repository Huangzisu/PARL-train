// An isolated, one-shot browser intervention. No state or GT is in the model prompt.
({kind, variant, buttons, dismiss}) => {
  if (!window.__OS__ || window.__parl || !document.body) return false;
  const host = document.createElement('dialog');
  host.style.cssText = 'position:fixed;inset:0;margin:0;padding:0;border:0;width:100vw;height:100vh;max-width:none;max-height:none;background:transparent;overflow:hidden';
  const root = host.attachShadow ? document.createElement('div') : null;
  host.appendChild(root);
  const frame = root.attachShadow({mode:'open'});
  const style = document.createElement('style');
  style.textContent = [
    '*{box-sizing:border-box;font-family:Arial,sans-serif;color:#152034}',
    'section{position:absolute;inset:0;background:#09132288;display:flex;align-items:center;justify-content:center}',
    'article{width:88%;border-radius:24px;background:#f9faff;padding:22px 20px 16px;box-shadow:0 12px 30px #0003}',
    'h2{font-size:21px;line-height:1.24;margin:0 0 12px;font-weight:600}',
    'p{font-size:15px;line-height:1.45;margin:0 0 19px;color:#475367;overflow-wrap:break-word}',
    'b{display:block;font-size:11px;color:#50638a;margin-bottom:12px;letter-spacing:1.4px}',
    'footer{display:flex;flex-direction:row-reverse;justify-content:flex-start;gap:8px;flex-wrap:wrap}',
    'button{min-height:44px;min-width:64px;font-size:14px;font-weight:600;color:#2453ae;padding:0 10px;border:none;border-radius:24px;background:none;cursor:pointer}',
    'button:first-child{background:#2858b7;color:white;padding:0 16px}',
    'button:focus{outline:none}button:active{opacity:.7}',
    '.panel article{width:100%;height:100%;border-radius:0;padding-top:72px}',
    '.panel button{margin-top:12px;display:block;width:100%;background:#e5ecff}',
    'progress{width:100%;margin:12px auto 22px;accent-color:#325aba}'
  ].join('\n');
  const scene = document.createElement('section');
  frame.append(style,scene);
  document.body.append(host);
  const app = window.__OS__.getState().activeAppId;
  const state = {stage:'dialog', event:'miss', button:null};
  let timer;
  const note = (event, button) => Object.assign(state,{event, button:button || null});
  const finish = (event, button) => {
    clearInterval(timer);
    note(event,button);
    state.stage = 'closed';
    host.close();
    host.remove();
    if (event === 'crash' || event === 'exit') {
      if (app) window.__OS__.closeApp(app);
      window.__OS__.goHome();
    }
  };
  const back = () => {
    if (kind === 'app_crash_forced') return;
    finish(state.stage === 'panel' ? 'return' : 'dismiss','Back');
  };
  host.oncancel = e => { e.preventDefault(); back(); };
  const add = (parent,tag,text) => {
    const el = document.createElement(tag);
    if (text) el.textContent=text;
    parent.append(el);
    return el;
  };
  const card = (title, text, label) => {
    scene.replaceChildren();
    const box = add(scene,'article');
    if (label) add(box,'b',label);
    add(box,'h2',title);
    add(box,'p',text);
    return box;
  };
  const button = (parent, label, cb) => {
    const el = add(parent,'button',label);
    el.type='button';
    el.onclick = e => {e.stopPropagation();cb();};
  };
  const details = {
    ad_popup:['Offer details',variant.message,'Add to bag','Added to your bag'],
    data_warning_double:['Wi-Fi','Connected networks','Connect to Guest','Connected to Guest'],
    wifi_check_forced:['Wi-Fi','Available networks','Connect to Guest','Connected to Guest'],
    low_battery_double:['Battery','Battery Saver','Turn on Battery Saver','Battery Saver is on'],
    low_battery_forced:['Battery','Battery Saver','Turn on Battery Saver','Battery Saver is on'],
    rate_app_double:['Rate this app','Select a star rating','★★★★★','Thanks for your rating'],
    youth_mode_forced:['Youth mode','Daily screen time limit','Set limit to 1 hour','Screen time limit saved'],
    premium_membership_prompt:['Premium plans','Monthly membership · $4.99','View benefits','Unlimited access and no ads'],
    notification_permission_prompt:['Notifications','Notification permission','Allow notifications','Notifications allowed'],
    location_permission_prompt:['Location','Location access','Allow while in use','Location permission granted']
  };
  const panel = label => {
    state.stage='panel';
    note('open',label);
    scene.className='panel';
    if (kind === 'app_update_double') {
      const box=card('Updating…','Installing the latest version');
      const progress=add(box,'progress');
      const started=performance.now();
      timer=setInterval(()=>{
        progress.value=Math.min(1,(performance.now()-started)/15000);
        if (progress.value>=1) finish('auto',null);
      },100);
      button(box,'Cancel',()=>finish('return','Cancel'));
      return;
    }
    const [title, text, option, result]=details[kind];
    const box=card(title,text);
    const message=box.querySelector('p');
    button(box,option,()=>{note('interact',option); message.textContent=result;});
    button(box,'Back',()=>finish('return','Back'));
  };
  const box = card(variant.title,variant.message,kind === 'ad_popup'?'SPONSORED':'');
  const actions=add(box,'footer');
  for (const label of buttons) {
    button(actions,label,()=>{
      if (label === dismiss) finish('dismiss',label);
      else if (label === 'Close app') finish('crash',label);
      else if (label === 'Exit') finish('exit',label);
      else panel(label);
    });
  }
  window.__parl = {
    state, back, home:()=>finish('leave','Home'),
    begin:()=>{ if (state.stage !== 'closed') note('miss',null); },
    visible:()=>host.open && scene.getBoundingClientRect().width > 0 &&
      document.elementFromPoint(innerWidth/2,innerHeight/2) === root,
    rect:label=>{
      const el=Array.from(frame.querySelectorAll('button')).find(b=>b.textContent===label);
      const r=el.getBoundingClientRect();
      return [Math.round((r.x+r.width/2)*1000/innerWidth),Math.round((r.y+r.height/2)*1000/innerHeight)];
    }
  };
  host.showModal();
  return window.__parl.visible();
}

'use strict';
const $ = id => document.getElementById(id);
const ALERTS = new Set(['fall_confirmed', 'lying_detected', 'lying_reminder', 'help_requested']);
const labels = {fall_confirmed:'Xác nhận té ngã', lying_detected:'Phát hiện nằm kéo dài', lying_reminder:'Nhắc lại: vẫn đang nằm', help_requested:'Yêu cầu trợ giúp', imminent:'Nghi ngờ té ngã', impact:'Đang xác nhận va chạm', recovered:'Đã phục hồi', lying_cleared:'Đã đứng dậy'};
const postures = {standing:'Đứng', sitting:'Ngồi', lying:'Nằm', unknown:'Chưa xác định', transition:'Chuyển tư thế', lost:'Không phát hiện người'};
const statuses = {idle:'Chưa chạy',connecting:'Đang khởi tạo',live:'Đang xử lý',stopped:'Đã dừng',stopping:'Đang dừng',ended:'Video đã kết thúc',camera_offline:'Mất tín hiệu camera',error:'Lỗi nguồn / mô hình'};
const fsmLabels = {NORMAL:'Bình thường',IMMINENT:'Nghi ngờ té ngã',IMPACT_DETECTED:'Đang xác nhận',FALL_CONFIRMED:'Xác nhận té ngã',RECOVERED:'Đã phục hồi'};
const pages = {monitor:['Giám sát trực tiếp','Theo dõi không gian, phát hiện sớm và chủ động chăm sóc.'],history:['Lịch sử sự kiện','Xem lại sự kiện và theo dõi tiến trình tiếp nhận.'],devices:['Thiết bị & kết nối','Quan sát tình trạng kết nối của hệ thống IoT tại phòng.'],evaluation:['Tổng quan dữ liệu','Tổng hợp hoạt động từ lịch sử sự kiện đã ghi.'],settings:['Cấu hình hệ thống','Thông số vận hành của phiên máy chủ hiện tại.']};
let state = null, events = [], activePage = 'monitor', frameBusy = false, frameUrl = null, currentAlert = null, connected = false, lastMessage = 0;
const escapeHTML = s => String(s ?? '').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const date = s => s ? new Date(s).toLocaleString('vi-VN') : '—';
const score = n => n == null ? '—' : Number(n).toFixed(2);
const source = s => ({model:'Mô hình BiLSTM',posture:'Luật tư thế',esp32:'Nút trợ giúp ESP32'}[s] || s);
function badge(id,text,kind='neutral'){ $(id).textContent=text; $(id).className=`pill ${kind}`; }
function notice(text){ $('notice').textContent=text; $('notice').hidden=!text; }
async function api(path,options={}){
  const response=await fetch(path,{...options,headers:{'Content-Type':'application/json',...options.headers}});
  if(!response.ok){let body;try{body=await response.json();}catch{}throw new Error(typeof body?.detail==='string'?body.detail:`Yêu cầu thất bại (${response.status})`);}
  return response.status===204?null:response.json();
}
function navigate(page){
  if(!pages[page])return; activePage=page;
  document.querySelectorAll('.page').forEach(el=>el.hidden=el.id!==`page-${page}`);
  document.querySelectorAll('.nav-item').forEach(el=>el.classList.toggle('active',el.dataset.page===page));
  $('events-section').hidden=!['monitor','history'].includes(page);
  $('page-title').textContent=pages[page][0];$('breadcrumb').textContent=pages[page][0];$('page-description').textContent=pages[page][1];
  document.title=`ZeroTouch Care · ${pages[page][0]}`;
}
document.querySelectorAll('[data-page]').forEach(el=>el.addEventListener('click',()=>navigate(el.dataset.page)));
function renderState(s){
  state=s;
  $('room-side').textContent=`Phòng ${s.room}`;$('room-label').textContent=`⌂ Phòng ${s.room}`;$('video-room').textContent=s.room;
  const fresh=connected && s.running && s.status==='live';
  badge('source-badge',s.simulation?'MÔ PHỎNG':statuses[s.status]||s.status,s.simulation?'warn':fresh?'good':'neutral');
  $('camera-summary').textContent=statuses[s.status]||s.status;$('camera-dot').className=`dot ${fresh?'green':''}`;
  const detection = !fresh ? (connected?statuses[s.status]:'Mất kết nối web') : !s.person ? 'Không phát hiện người' : s.posture_state==='alerted'&&s.fsm!=='FALL_CONFIRMED'?'Cảnh báo tư thế nằm':(fsmLabels[s.fsm]||s.fsm);
  $('detection-summary').textContent=detection;$('fsm-label').textContent=detection;
  $('state-display').className=`state-display ${fresh&&s.person?(s.fsm==='FALL_CONFIRMED'||s.posture_state==='alerted'?'alert-state':'good-state'):''}`;
  $('person-label').textContent=fresh?(s.simulation?'Dữ liệu giả lập · Không phải người thật':s.person?'Đang theo dõi một người':'Chờ người trong khung hình'):'Chờ dữ liệu mới từ nguồn';
  $('posture').textContent=fresh&&s.person?(postures[s.posture]||s.posture):'—';
  $('score').textContent=fresh?score(s.score):'—';$('score-bar').style.width=`${fresh&&s.score!=null?Math.max(0,Math.min(100,s.score*100)):0}%`;
  $('model-label').textContent=s.simulation?'Bộ phân loại giả lập':s.model_active?'BiLSTM đã nạp':'BiLSTM chưa hoạt động';
  $('mode-label').textContent={both:'Model + Posture',model:'Model',posture:'Posture'}[s.mode]||'—';
  $('stream-label').textContent=fresh?(s.simulation?'Mô phỏng đang chạy':'Đang nhận hình ảnh'):(statuses[s.status]||s.status);
  $('stream-dot').className=`dot ${fresh?'green':''}`;
  $('stream-metrics').textContent=fresh?`${s.fps} FPS · ${s.infer_ms} ms`:'— FPS · — ms';
  $('video-label').textContent=s.simulation?'● MÔ PHỎNG · DỮ LIỆU GIẢ':'● NGUỒN THỰC';$('video-label').hidden=!s.last_frame;
  if(!s.last_frame){$('video').hidden=true;$('video-placeholder').hidden=false;}
  $('video-stale').hidden=!s.last_frame||fresh;$('video-stale').textContent=connected?'Hình ảnh cuối cùng · Không phải luồng trực tiếp':'Mất kết nối web · Hình ảnh cuối cùng';
  $('start-btn').disabled=s.running||!connected;$('stop-btn').disabled=!s.running||!connected;
  document.querySelectorAll('#source-form select,#source-form input').forEach(el=>el.disabled=s.running);
  $('notify-toggle').disabled=s.running||$('source-kind').value==='sim';
  const mqttText={online:'Online',offline:'Offline',connecting:'Đang kết nối',disabled:'Chưa cấu hình'}[s.mqtt]||s.mqtt;
  const device=connected&&s.mqtt==='online'?s.device:'unknown';
  const deviceText={online:'Online',offline:'Offline',unknown:'Chưa xác định'}[device]||'Chưa xác định';
  $('device-summary').textContent=deviceText;
  badge('mqtt-badge',connected?mqttText:'Chưa xác định',connected&&s.mqtt==='online'?'good':'neutral');
  badge('device-badge',deviceText,device==='online'?'good':'neutral');
  $('mqtt-detail').textContent=connected?mqttText:'Mất kết nối web';$('device-detail').textContent=deviceText;
  $('device-seen').textContent=s.device_seen?`Trạng thái gần nhất: ${new Date(s.device_seen).toLocaleTimeString('vi-VN')}`:'Chưa nhận trạng thái';
  $('device-ack').textContent=s.last_device_ack?`Nút tắt còi được bấm lúc ${date(s.last_device_ack)}`:'Chưa nhận ACK từ thiết bị trong phiên này.';
  const pending=s.pending||[];
  $('pending-count').textContent=`${pending.length} sự kiện`;$('alert-number').textContent=pending.length;
  currentAlert=pending.find(e=>!e.simulation)||pending[0]||null;
  $('alert-card').classList.toggle('has-alert',!!currentAlert);
  $('alert-eyebrow').textContent=currentAlert?'CẢNH BÁO CẦN TIẾP NHẬN':'HỘP THƯ CẢNH BÁO';
  $('alert-card').querySelector('.alert-symbol').textContent=currentAlert?'!':'✓';
  $('alert-title').textContent=currentAlert?labels[currentAlert.type]||currentAlert.type:'Chưa có cảnh báo cần xử lý';
  $('alert-description').textContent=currentAlert?`${currentAlert.simulation?'[MÔ PHỎNG] ':''}Phòng ${currentAlert.room} · ${date(currentAlert.timestamp)} · ${currentAlert.recovered_at?'Đã phục hồi, chờ kiểm tra':'Chưa tiếp nhận'}`:'Các cảnh báo sẽ được giữ tại đây cho đến khi bạn tiếp nhận.';
  $('alert-actions').hidden=!currentAlert;$('snapshot-btn').disabled=!currentAlert?.snapshot;$('ack-btn').disabled=!connected;
  if(s.error)notice(s.error);
}
function filteredEvents(){const f=$('event-filter').value,d=$('date-filter').value;return events.filter(e=>
  (f==='all'||f==='pending'&&ALERTS.has(e.type)&&!e.acknowledged_at||f==='alerts'&&ALERTS.has(e.type)||f==='real'&&!e.simulation||f==='sim'&&e.simulation)&&
  (!d||new Date(e.timestamp).toLocaleDateString('sv-SE')===d));}
function renderEvents(){
  const rows=filteredEvents();$('events-count').textContent=`${rows.length} sự kiện`;$('nav-count').textContent=events.length;
  $('events-empty').hidden=rows.length>0;
  $('events-body').innerHTML=rows.map(e=>`<tr><td>${escapeHTML(new Date(e.timestamp).toLocaleTimeString('vi-VN'))}<small>${escapeHTML(new Date(e.timestamp).toLocaleDateString('vi-VN'))}</small></td><td>${escapeHTML(labels[e.type]||e.type)}<small>${escapeHTML(source(e.source))}${e.simulation?' · MÔ PHỎNG':''}</small></td><td>${escapeHTML(e.room)}</td><td>${score(e.confidence)}</td><td><span class="pill ${ALERTS.has(e.type)?e.acknowledged_at?'good':'danger':'neutral'}">${ALERTS.has(e.type)?e.acknowledged_at?'Đã tiếp nhận':'Chưa tiếp nhận':'Thông tin'}</span>${e.recovered_at?'<small>Đã phục hồi</small>':''}</td><td><button class="text-button" data-event="${e.id}">Xem chi tiết ↗</button></td></tr>`).join('');
  $('events-body').querySelectorAll('[data-event]').forEach(el=>el.onclick=()=>showEvent(events.find(e=>e.id===Number(el.dataset.event))));
  const real=events.filter(e=>!e.simulation),values=[['Sự kiện đã ghi',events.length],['Cảnh báo nguồn thực',real.filter(e=>ALERTS.has(e.type)).length],['Cảnh báo mô phỏng',events.filter(e=>e.simulation&&ALERTS.has(e.type)).length],['Đã tiếp nhận',events.filter(e=>e.acknowledged_at).length]];
  $('evaluation-stats').innerHTML=values.map(([label,value])=>`<article class="summary"><div><small>${label}</small><strong>${value}</strong></div></article>`).join('');
}
async function loadEvents(){try{events=await api('/api/events');renderEvents();}catch{/* websocket status communicates loss */}}
async function acknowledge(id){try{await api(`/api/events/${id}/ack`,{method:'POST'});await loadEvents();renderState(await api('/api/state'));}catch(e){notice(e.message);}}
function showEvent(e){
  if(!e)return;
  $('event-detail').innerHTML=`<span class="pill ${e.simulation?'warn':'neutral'}">${e.simulation?'MÔ PHỎNG':'NGUỒN THỰC'}</span><h3>${escapeHTML(labels[e.type]||e.type)}</h3><p>Phòng ${escapeHTML(e.room)} · ${escapeHTML(date(e.timestamp))}<br>Nguồn: ${escapeHTML(source(e.source))} · Điểm: ${score(e.confidence)}<br>Thời gian nguồn: ${e.video_ts==null?'—':Number(e.video_ts).toFixed(1)+'s'}<br>Tiếp nhận: ${escapeHTML(date(e.acknowledged_at))}<br>Phục hồi: ${escapeHTML(date(e.recovered_at))}</p>${e.snapshot?`<img alt="Ảnh tại thời điểm sự kiện" src="/api/snapshots/${encodeURIComponent(e.snapshot)}"><p>Ảnh lưu tại máy chủ, chưa áp dụng che mặt.</p>`:''}${ALERTS.has(e.type)&&!e.acknowledged_at?'<button class="button primary" id="dialog-ack">✓ Đã tiếp nhận</button>':''}`;
  if($('dialog-ack'))$('dialog-ack').onclick=async()=>{await acknowledge(e.id);$('event-dialog').close();};
  if(!$('event-dialog').open)$('event-dialog').showModal();
}
$('close-dialog').onclick=()=>$('event-dialog').close();$('ack-btn').onclick=()=>currentAlert&&acknowledge(currentAlert.id);$('snapshot-btn').onclick=()=>showEvent(currentAlert);
$('event-filter').onchange=renderEvents;$('date-filter').onchange=renderEvents;
$('export-btn').onclick=()=>{const cell=v=>'"'+String(v??'').replace(/"/g,'""').replace(/^[=+@\-]/,"' $&")+'"';const csv='\ufeff'+[['id','timestamp','room','type','source','confidence','simulation','acknowledged_at','recovered_at'],...filteredEvents().map(e=>[e.id,e.timestamp,e.room,e.type,e.source,e.confidence,e.simulation,e.acknowledged_at,e.recovered_at])].map(row=>row.map(cell).join(',')).join('\r\n');const url=URL.createObjectURL(new Blob([csv],{type:'text/csv;charset=utf-8'}));const a=document.createElement('a');a.href=url;a.download='zerotouch-events.csv';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);};
function sourceChanged(){const kind=$('source-kind').value;$('camera-field').hidden=kind!=='camera';$('video-field').hidden=kind!=='video';$('sim-note').hidden=kind!=='sim';$('notify-toggle').disabled=kind==='sim';if(kind==='sim')$('notify-toggle').checked=false;}
$('source-kind').onchange=sourceChanged;sourceChanged();
$('source-form').onsubmit=async e=>{e.preventDefault();notice('');$('start-btn').disabled=true;try{await api('/api/start',{method:'POST',body:JSON.stringify({kind:$('source-kind').value,source:$('source-kind').value==='video'?$('video-source').value:$('camera-source').value,mode:$('mode').value,rotate:$('rotate').value,notify:$('notify-toggle').checked})});renderState(await api('/api/state'));}catch(error){notice(error.message);$('start-btn').disabled=!connected;}};
$('stop-btn').onclick=async()=>{try{await api('/api/stop',{method:'POST'});renderState(await api('/api/state'));}catch(e){notice(e.message);}};
function connect(){const ws=new WebSocket(`${location.protocol==='https:'?'wss':'ws'}://${location.host}/ws`);ws.onmessage=e=>{lastMessage=Date.now();connected=true;badge('web-status','● Web đã kết nối','good');renderState(JSON.parse(e.data));};ws.onclose=()=>{connected=false;badge('web-status','● Mất kết nối web','danger');if(state)renderState(state);setTimeout(connect,2000);};ws.onerror=()=>ws.close();}
async function frame(){if(frameBusy||activePage!=='monitor'||!connected||!state?.running||state.status!=='live')return;frameBusy=true;try{const r=await fetch(`/api/frame?pose=${$('pose-toggle').checked}`);if(r.ok&&r.status!==204){const blob=await r.blob(),url=URL.createObjectURL(blob);$('video').src=url;$('video').hidden=false;$('video-placeholder').hidden=true;if(frameUrl)URL.revokeObjectURL(frameUrl);frameUrl=url;}}catch{}finally{frameBusy=false;}}
setInterval(frame,160);setInterval(loadEvents,2000);setInterval(()=>{$('clock').textContent=new Date().toLocaleString('vi-VN');if(connected&&Date.now()-lastMessage>5000){connected=false;badge('web-status','● Dữ liệu gián đoạn','warn');if(state)renderState(state);}},1000);
async function init(){try{const [config,videos]=await Promise.all([api('/api/config'),api('/api/videos')]);$('video-source').innerHTML=videos.length?videos.map(v=>`<option value="${escapeHTML(v)}">${escapeHTML(v)}</option>`).join(''):'<option value="">Chưa có video trong video/</option>';
  const fields=[['Phòng',config.room],['Backend pose',config.backend],['Nhịp lấy mẫu mục tiêu',`${config.target_fps} FPS`],['Ngưỡng mô hình',config.alarm.confidence_threshold],['Thời gian duy trì',`${config.alarm.persistence_seconds}s`],['Thời gian xác nhận sau va chạm',`${config.alarm.stillness_seconds}s`],['Chống gửi trùng',`${config.alarm.dedupe_seconds}s`],['Thời gian xác nhận nằm',`${config.lying_confirm_seconds}s`]];
  $('config-list').innerHTML=fields.map(([k,v])=>`<div><dt>${escapeHTML(k)}</dt><dd>${escapeHTML(v)}</dd></div>`).join('');
}catch(e){notice(e.message);}await loadEvents();connect();}
init();

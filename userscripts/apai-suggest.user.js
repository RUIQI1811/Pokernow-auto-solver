// ==UserScript==
// @name         apai PokerNow suggestions
// @namespace    apai
// @version      0.3
// @description  Shows the local solver's suggestion for YOUR seat. Reads only what your screen shows; never clicks. Private tables where everyone knows only.
// @match        https://www.pokernow.com/games/*
// @match        https://www.pokernow.club/games/*
// @grant        GM_xmlhttpRequest
// @connect      127.0.0.1
// ==/UserScript==

(function () {
  'use strict';
  const SERVER = 'http://127.0.0.1:8765/state';

  // Same reader as READ_JS in src/apai/live/pokernow_dom.py (a test keeps them identical).
  const read = () => (() => {
  const t = document.querySelector('.table');
  if (!t) return null;
  const cardInfo = c => c.className;
  const players = [...document.querySelectorAll('.table-player')].map(p => {
    const you = p.classList.contains('you-player');
    return {
      cls: p.className,
      name: p.querySelector('.table-player-name-text')?.textContent ?? null,
      stack: p.querySelector('.table-player-stack')?.textContent ?? null,
      bet: p.querySelector('.table-player-bet-value')?.textContent ?? null,
      cards: you ? [...p.querySelectorAll('.card-container')].map(cardInfo) : [],
    };
  });
  return {
    players,
    board: [...document.querySelectorAll('.table-cards .card-container')].map(cardInfo),
    dealer: document.querySelector('.dealer-button-ctn')?.className ?? null,
    blinds: document.querySelector('.blind-value-ctn, .blind-value')?.textContent ?? null,
  };
})();

  function show(text, idle) {
    let box = document.getElementById('apai-suggest');
    if (!box) {
      box = document.createElement('div');
      box.id = 'apai-suggest';
      document.body.appendChild(box);
    }
    box.style.cssText = 'position:fixed;top:8px;left:8px;z-index:99999;padding:6px 10px;border-radius:6px;' +
      'pointer-events:none;white-space:pre-line;background:#111c;font-family:sans-serif;' +
      (idle ? 'color:#aaa;font-size:12px;' : 'color:#ffe066;font-size:18px;font-weight:bold;');
    box.textContent = text;
  }

  function render(r) {
    if (r.text) show(r.text, false);
    else if (r.seated) show('apai：已连接，等你的回合' + (r.status ? '\n' + r.status : ''), true);
    else show('apai：已连接，还没认出你的座位和底牌', true);
  }

  let busy = false;
  setInterval(() => {
    if (busy) return;
    busy = true;
    let state = null;
    try { state = read(); } catch (e) { state = null; }
    GM_xmlhttpRequest({
      method: 'POST',
      url: SERVER,
      data: JSON.stringify(state),
      headers: { 'Content-Type': 'application/json' },
      timeout: 2000,
      onload: r => { busy = false; try { render(JSON.parse(r.responseText)); } catch (e) {} },
      onerror: () => { busy = false; show('apai：本地程序没开', false); },
      ontimeout: () => { busy = false; },
    });
  }, 300);
})();

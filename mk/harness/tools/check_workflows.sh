#!/usr/bin/env bash
# Parse-check every workflow script (plain JS inside an async body) before launching it. A raw backtick inside a
# template literal broke fanout.js on 2026-10-21 (the launch failed with a parse error). Run after ANY edit.
cd "$(dirname "${BASH_SOURCE[0]}")/../workflows" || exit 2
rc=0
for f in *.js; do
  node -e "
const fs=require('fs'); let s=fs.readFileSync('$f','utf8').replace(/^export const meta/m,'const meta');
try { new Function('args','agent','parallel','pipeline','phase','log','budget','workflow','(async()=>{'+s+'})'); console.log('ok   $f'); }
catch(e) { console.log('FAIL $f: '+e.message); process.exit(1); }" || rc=1
done
exit $rc

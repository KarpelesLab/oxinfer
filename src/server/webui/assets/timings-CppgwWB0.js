function e(e,t,n=!1){let r=e=>String(e).padStart(2,`0`),i=Math.floor(e/36e5),a=Math.floor(e/6e4)%60,o=Math.floor(e/1e3)%60;return(n&&!i?``:r(i)+`:`)+r(a)+`:`+r(o)+t+String(e%1e3).padStart(3,`0`)}function t(t){return e(Math.max(0,Math.round(t*1e3)),`.`,!0)}function n(t,n){let r=[],i=n?`.`:`,`;for(let{text:a,start:o,end:s}of t){if(!a.trim()||!Number.isFinite(o)||!Number.isFinite(s))continue;let t=Math.max(0,Math.round(o*1e3)),c=Math.max(t+1,Math.round(s*1e3)),l=a.trim().replace(/[\r\n]+/g,` `).replaceAll(`&`,`&amp;`).replaceAll(`<`,`&lt;`).replaceAll(`>`,`&gt;`),u=n?``:r.length+1+`
`;r.push(u+e(t,i)+` --> `+e(c,i)+`
`+l)}return(n?`WEBVTT

`:``)+r.join(`

`)+`
`}export{t as n,n as t};
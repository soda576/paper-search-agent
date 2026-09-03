/* 十版铅绘学术图标：石墨线稿 + 手绘抖动滤镜 + 纸纹，输出 1024 母版。 */
(function () {
  var G = "#2b2823";
  var C = "#96241c";
  var PAPER = "#f4efe3";

  function defs(id, seed, wobble) {
    return '' +
      '<filter id="p' + id + '" x="-14%" y="-14%" width="128%" height="128%">' +
        '<feTurbulence type="fractalNoise" baseFrequency="0.016" numOctaves="3" seed="' + seed + '" result="t"/>' +
        '<feDisplacementMap in="SourceGraphic" in2="t" scale="' + (wobble || 10) + '" xChannelSelector="R" yChannelSelector="G"/>' +
      '</filter>' +
      '<filter id="s' + id + '" x="-30%" y="-60%" width="160%" height="220%">' +
        '<feGaussianBlur stdDeviation="16"/>' +
      '</filter>' +
      '<filter id="g' + id + '">' +
        '<feTurbulence type="fractalNoise" baseFrequency="0.86" numOctaves="4" seed="' + (seed + 7) + '" result="n"/>' +
        '<feColorMatrix in="n" type="matrix" values="0 0 0 0 0.17 0 0 0 0 0.155 0 0 0 0 0.13 0 0 0 0.55 0"/>' +
      '</filter>' +
      '<pattern id="h' + id + '" width="26" height="26" patternUnits="userSpaceOnUse" patternTransform="rotate(38)">' +
        '<line x1="0" y1="0" x2="0" y2="26" stroke="' + G + '" stroke-width="7" opacity=".30"/>' +
      '</pattern>' +
      '<pattern id="x' + id + '" width="34" height="34" patternUnits="userSpaceOnUse" patternTransform="rotate(-31)">' +
        '<line x1="0" y1="0" x2="0" y2="34" stroke="' + G + '" stroke-width="6" opacity=".20"/>' +
      '</pattern>' +
      '<pattern id="l' + id + '" width="30" height="30" patternUnits="userSpaceOnUse" patternTransform="rotate(76)">' +
        '<line x1="0" y1="0" x2="0" y2="30" stroke="' + G + '" stroke-width="5" opacity=".17"/>' +
      '</pattern>' +
      '<clipPath id="c' + id + '"><rect x="92" y="92" width="840" height="840" rx="186"/></clipPath>';
  }

  function st(width, opacity, color) {
    return 'stroke="' + (color || G) + '" stroke-width="' + width + '"' +
      (opacity ? ' opacity="' + opacity + '"' : '');
  }

  /* ---------- Ⅰ 展卷 ---------- */
  function book() {
    return '' +
      '<path d="M512 318C436 262 322 244 214 268L214 706C322 682 436 700 512 762Z" ' + st(30) + '/>' +
      '<path d="M512 318C588 262 702 244 810 268L810 706C702 682 588 700 512 762Z" ' + st(30) + '/>' +
      '<path d="M512 318L512 762" ' + st(26, ".9") + '/>' +
      '<path d="M214 706L214 736C322 712 436 730 512 792" ' + st(18, ".55") + '/>' +
      '<path d="M810 706L810 736C702 712 588 730 512 792" ' + st(18, ".55") + '/>' +
      '<path d="M266 372C324 360 386 364 440 384M266 448C324 436 386 440 440 460M266 524C324 512 386 516 440 536M266 600C318 588 376 592 428 610" ' + st(14, ".62") + '/>' +
      '<path d="M584 384C638 364 700 360 758 372M584 460C638 440 700 436 758 448M584 536C638 516 700 512 758 524M596 610C648 592 706 588 758 600" ' + st(14, ".62") + '/>' +
      '<path d="M452 372L506 414M440 448L506 494M436 524L506 572M444 598L506 646" ' + st(12, ".45") + '/>' +
      '<path d="M568 372L518 414M580 448L518 494M584 524L518 572M576 598L518 646" ' + st(12, ".45") + '/>';
  }

  /* ---------- Ⅱ 灯下 ---------- */
  function lamp() {
    return '' +
      '<path d="M512 128L512 226" ' + st(22) + '/>' +
      '<path d="M512 226C398 226 320 302 314 404L710 404C704 302 626 226 512 226Z" ' + st(30) + '/>' +
      '<path d="M314 404L710 404" ' + st(20, ".7") + '/>' +
      '<path d="M352 348C382 300 440 270 502 264" ' + st(14, ".45") + '/>' +
      '<path d="M346 430L678 430L790 656L234 656Z" fill="url(#l' + "$" + ')" stroke="none"/>' +
      '<path d="M214 742L810 742" ' + st(28) + '/>' +
      '<path d="M512 640C462 610 392 602 328 614L328 712C392 700 462 708 512 738Z" ' + st(24) + '/>' +
      '<path d="M512 640C562 610 632 602 696 614L696 712C632 700 562 708 512 738Z" ' + st(24) + '/>' +
      '<path d="M512 640L512 738" ' + st(16, ".7") + '/>' +
      '<path d="M366 654C400 648 436 652 464 664M560 664C588 652 624 648 658 654" ' + st(12, ".6") + '/>';
  }

  /* ---------- Ⅲ 笔与镜 ---------- */
  function loupe() {
    return '' +
      '<path d="M250 176L612 176L784 348L784 848L250 848Z" ' + st(24, ".55") + '/>' +
      '<path d="M612 176L612 348L784 348" ' + st(20, ".5") + '/>' +
      '<path d="M306 430L520 430M306 512L470 512M306 594L438 594" ' + st(14, ".4") + '/>' +
      '<circle cx="540" cy="500" r="206" ' + st(34) + ' fill="' + PAPER + '"/>' +
      '<circle cx="540" cy="500" r="170" ' + st(12, ".5") + '/>' +
      '<path d="M420 452C456 400 520 372 584 376" ' + st(14, ".45") + '/>' +
      '<path d="M436 470L644 470M436 534L604 534M436 598L560 598" ' + st(18, ".75") + '/>' +
      '<path d="M686 646L812 772" ' + st(46) + '/>' +
      '<path d="M664 624L712 672" ' + st(26, ".8") + '/>';
  }

  /* ---------- Ⅳ 引用网 ---------- */
  function graph() {
    return '' +
      '<path d="M232 168L668 168L792 292L792 856L232 856Z" ' + st(26, ".55") + '/>' +
      '<path d="M668 168L668 292L792 292" ' + st(22, ".5") + '/>' +
      '<path d="M352 336L618 292M352 336L512 528M618 292L512 528M618 292L692 596M512 528L338 672M512 528L692 596M338 672L512 528M338 672L640 760M692 596L640 760" ' + st(14, ".62") + '/>' +
      '<circle cx="352" cy="336" r="34" fill="' + PAPER + '" ' + st(24) + '/>' +
      '<circle cx="618" cy="292" r="34" fill="' + PAPER + '" ' + st(24) + '/>' +
      '<circle cx="338" cy="672" r="30" fill="' + PAPER + '" ' + st(22) + '/>' +
      '<circle cx="692" cy="596" r="30" fill="' + PAPER + '" ' + st(22) + '/>' +
      '<circle cx="640" cy="760" r="26" fill="' + PAPER + '" ' + st(20) + '/>' +
      '<circle cx="512" cy="528" r="62" fill="' + C + '" stroke="none"/>' +
      '<circle cx="512" cy="528" r="78" ' + st(16, ".55") + '/>';
  }

  /* ---------- Ⅴ 朱砂印 ---------- */
  function seal() {
    return '' +
      '<path d="M512 226C534 254 546 282 546 308" ' + st(48, "1", "#f7efe6") + '/>' +
      '<path d="M272 396C428 362 596 362 752 396" ' + st(48, "1", "#f7efe6") + '/>' +
      '<path d="M566 410C544 540 470 668 302 780" ' + st(50, "1", "#f7efe6") + '/>' +
      '<path d="M452 452C512 578 606 690 748 776" ' + st(50, "1", "#f7efe6") + '/>' +
      '<path d="M272 396C428 362 596 362 752 396" ' + st(14, ".22", "#2b2823") + '/>' +
      '<path d="M212 812C360 848 664 848 812 812" ' + st(18, ".28", "#f7efe6") + '/>';
  }

  /* ---------- Ⅵ 学术鸮 ---------- */
  function owl() {
    return '' +
      '<path d="M302 274L266 168L378 236" ' + st(26) + '/>' +
      '<path d="M722 274L758 168L646 236" ' + st(26) + '/>' +
      '<path d="M512 196C352 196 262 322 268 470C274 646 372 806 512 806C652 806 750 646 756 470C762 322 672 196 512 196Z" ' + st(30) + '/>' +
      '<circle cx="416" cy="432" r="88" fill="' + PAPER + '" ' + st(24) + '/>' +
      '<circle cx="608" cy="432" r="88" fill="' + PAPER + '" ' + st(24) + '/>' +
      '<circle cx="428" cy="440" r="30" fill="' + G + '" stroke="none"/>' +
      '<circle cx="596" cy="440" r="30" fill="' + G + '" stroke="none"/>' +
      '<path d="M512 486L474 556L550 556Z" ' + st(20) + '/>' +
      '<path d="M356 606C400 640 456 656 512 656C568 656 624 640 668 606" ' + st(16, ".6") + '/>' +
      '<path d="M382 676C424 706 468 718 512 718C556 718 600 706 642 676" ' + st(14, ".5") + '/>' +
      '<path d="M410 742C444 764 478 774 512 774C546 774 580 764 614 742" ' + st(12, ".42") + '/>' +
      '<path d="M214 818L810 818" ' + st(26) + '/>' +
      '<path d="M446 806L420 842M478 806L470 844M578 806L604 842M546 806L554 844" ' + st(14, ".7") + '/>';
  }

  /* ---------- Ⅶ 沙漏 ---------- */
  function hourglass() {
    return '' +
      '<path d="M286 176L738 176" ' + st(22, ".8") + '/>' +
      '<path d="M296 226L728 226" ' + st(38) + '/>' +
      '<path d="M296 798L728 798" ' + st(38) + '/>' +
      '<path d="M286 848L738 848" ' + st(22, ".8") + '/>' +
      '<path d="M338 248C338 402 462 470 512 512C562 470 686 402 686 248Z" ' + st(26) + '/>' +
      '<path d="M338 776C338 622 462 554 512 512C562 554 686 622 686 776Z" ' + st(26) + '/>' +
      '<path d="M360 268L664 268C640 356 560 420 512 456C464 420 384 356 360 268Z" fill="url(#h' + "$" + ')" stroke="none"/>' +
      '<path d="M400 754C444 664 580 664 624 754Z" fill="url(#h' + "$" + ')" stroke="none"/>' +
      '<path d="M512 470L512 660" ' + st(14, ".75") + '/>' +
      '<path d="M382 300C396 366 434 424 480 468" ' + st(12, ".4") + '/>';
  }

  /* ---------- Ⅷ 圆规 ---------- */
  function compass() {
    return '' +
      '<path d="M512 126L512 186" ' + st(30) + '/>' +
      '<circle cx="512" cy="238" r="52" fill="' + PAPER + '" ' + st(28) + '/>' +
      '<circle cx="512" cy="238" r="14" fill="' + G + '" stroke="none"/>' +
      '<path d="M478 284L340 704" ' + st(30) + '/>' +
      '<path d="M546 284L684 704" ' + st(30) + '/>' +
      '<path d="M340 704L318 790" ' + st(16, ".85") + '/>' +
      '<path d="M664 660L712 660L694 786Z" ' + st(22) + '/>' +
      '<path d="M246 796C372 866 652 866 778 796" ' + st(16, ".6") + '/>' +
      '<path d="M246 796L262 830M778 796L762 830" ' + st(14, ".5") + '/>' +
      '<path d="M420 402C452 388 484 382 512 382" ' + st(12, ".4") + '/>';
  }

  /* ---------- Ⅸ 纸堆 ---------- */
  function stack() {
    var sheet = function (x, y, w, h, fold) {
      return '<path d="M' + x + ' ' + y + 'L' + (x + w - 96) + ' ' + y + 'L' + (x + w) + ' ' + (y + 96) +
        'L' + (x + w) + ' ' + (y + h) + 'L' + x + ' ' + (y + h) + 'Z" fill="' + PAPER + '" ' + st(26) + '/>' +
        (fold ? '<path d="M' + (x + w - 96) + ' ' + y + 'L' + (x + w - 96) + ' ' + (y + 96) + 'L' + (x + w) + ' ' + (y + 96) + '" ' + st(20, ".6") + '/>' : '');
    };
    return '' +
      sheet(206, 190, 500, 560, false) +
      sheet(258, 242, 500, 560, false) +
      sheet(310, 294, 500, 560, true) +
      '<path d="M366 400L700 400M366 470L748 470M366 540L748 540M366 610L660 610M366 680L700 680M366 750L580 750" ' + st(14, ".6") + '/>' +
      '<path d="M694 294L694 470L744 424L794 470L794 294Z" fill="url(#x' + "$" + ')" ' + st(20) + '/>' +
      '<path d="M242 786C330 820 620 828 760 786" ' + st(14, ".4") + '/>';
  }

  /* ---------- Ⅹ 星盘 ---------- */
  function astrolabe() {
    var ticks = "";
    for (var i = 0; i < 36; i++) {
      var a = (i * 10 * Math.PI) / 180;
      var long = i % 3 === 0;
      var r1 = long ? 250 : 268;
      ticks += '<path d="M' + (512 + Math.cos(a) * r1).toFixed(1) + ' ' + (512 + Math.sin(a) * r1).toFixed(1) +
        'L' + (512 + Math.cos(a) * 300).toFixed(1) + ' ' + (512 + Math.sin(a) * 300).toFixed(1) + '" ' +
        st(long ? 14 : 10, long ? ".8" : ".5") + '/>';
    }
    return '' +
      '<circle cx="512" cy="512" r="316" ' + st(30) + '/>' +
      '<circle cx="512" cy="512" r="238" ' + st(18, ".8") + '/>' +
      '<circle cx="512" cy="512" r="126" ' + st(22) + '/>' +
      ticks +
      '<path d="M512 274L512 750M274 512L750 512" ' + st(14, ".55") + '/>' +
      '<path d="M296 372L728 652" ' + st(26) + '/>' +
      '<circle cx="296" cy="372" r="26" fill="' + PAPER + '" ' + st(20) + '/>' +
      '<circle cx="728" cy="652" r="26" fill="' + PAPER + '" ' + st(20) + '/>' +
      '<path d="M620 344L636 388L680 404L636 420L620 464L604 420L560 404L604 388Z" fill="' + C + '" stroke="none"/>' +
      '<path d="M366 620C398 652 448 668 494 662" ' + st(12, ".45") + '/>';
  }

  var SETS = [
    { num: 1, seed: 3, slug: "open-book", name: "展卷", en: "OPEN BOOK", note: "摊开的书与书脊排线，最直白的阅读意象；页面文字线在 32px 以上仍可辨。", art: book },
    { num: 2, seed: 11, slug: "desk-lamp", name: "灯下", en: "DESK LAMP", note: "吊灯投下的光锥用平行排线，落在一本摊开的书上；叙事感最强。", art: lamp },
    { num: 3, seed: 5, slug: "loupe", name: "笔与镜", en: "LOUPE", note: "放大镜压在稿纸角上，镜内是检索命中的正文行；直指「可追溯」。", art: loupe },
    { num: 4, seed: 17, slug: "citation-graph", name: "引用网", en: "CITATION", note: "一页稿纸上的引文节点图，中心节点用朱砂；语义最贴近产品机制。", art: graph },
    { num: 5, seed: 23, slug: "seal", name: "朱砂印", en: "SEAL", note: "把界面里的朱砂方印放大成图标，「文」字用铅笔复描；与现有品牌标记完全一致。", art: seal, bg: C, grain: 0.16 },
    { num: 6, seed: 9, slug: "owl", name: "学术鸮", en: "OWL", note: "正面猫头鹰立于横杆，羽毛用弧向排线；学院象征，小尺寸靠剪影撑住。", art: owl },
    { num: 7, seed: 13, slug: "hourglass", name: "沙漏", en: "HOURGLASS", note: "上下两截玻璃与漏沙，沙堆用交叉排线；对应「时间与主题约束」的解析。", art: hourglass },
    { num: 8, seed: 27, slug: "compass", name: "圆规", en: "COMPASS", note: "绘图圆规张开，一脚落针一脚夹铅笔，下方一道铅线弧；研究工具的通用符号。", art: compass },
    { num: 9, seed: 31, slug: "stack", name: "纸堆", en: "FOLIO", note: "三页递移的稿纸加一枚斜插书签，页内文字线；最像「文献堆」的朴素版本。", art: stack },
    { num: 10, seed: 19, slug: "astrolabe", name: "星盘", en: "ASTROLABE", note: "同心环、刻度与瞄准杆，朱砂四芒星标记定位；几何感最强，缩到 16px 最稳。", art: astrolabe }
  ];

  function renderTile(d, size) {
    var id = d.num + "_" + size;
    var bg = d.bg || PAPER;
    var art = d.art(id).split('url(#h$)').join('url(#h' + id + ')')
      .split('url(#x$)').join('url(#x' + id + ')')
      .split('url(#l$)').join('url(#l' + id + ')');
    return '<svg class="tile" width="' + size + '" height="' + size + '" viewBox="0 0 1024 1024" xmlns="http://www.w3.org/2000/svg">' +
      '<defs>' + defs(id, d.seed, d.wobble) + '</defs>' +
      (d.flat ? '' : '<ellipse cx="512" cy="940" rx="292" ry="24" fill="#3a352c" opacity=".16" filter="url(#s' + id + ')"/>') +
      '<rect x="92" y="92" width="840" height="840" rx="186" fill="' + bg + '"/>' +
      '<g clip-path="url(#c' + id + ')">' +
        '<g filter="url(#p' + id + ')" fill="none" stroke-linecap="round" stroke-linejoin="round">' + art + '</g>' +
        (d.flat ? '' : '<rect x="92" y="92" width="840" height="840" fill="url(#g' + id + ')" opacity="' + (d.grain || 0.1) + '" style="mix-blend-mode:multiply"/>') +
      '</g>' +
      (d.flat ? '' : '<rect x="103" y="103" width="818" height="818" rx="176" fill="none" stroke="' + G + '" stroke-width="6" opacity=".26"/>') +
      '<rect x="92" y="92" width="840" height="840" rx="186" fill="none" stroke="' + G + '" stroke-width="' + (d.ruleW || 8) + '" opacity="' + (d.ruleO || ".5") + '"/>' +
    '</svg>';
  }

  /* 16/32 档专用：同轮廓但加粗描边、去掉胸羽排线/爪/纸纹/阴影，眼环缩小留缝。 */
  var MICRO = {
    num: 106, seed: 9, slug: "owl-micro", name: "学术鸮", en: "OWL · MICRO",
    note: "小尺寸简化版：只保留耳羽、体形、双眼与横杆。",
    flat: true, wobble: 5, ruleW: 22, ruleO: ".6",
    art: function () {
      return '' +
        '<path d="M302 274L258 156L390 234" ' + st(48) + '/>' +
        '<path d="M722 274L766 156L634 234" ' + st(48) + '/>' +
        '<path d="M512 196C352 196 262 322 268 470C274 646 372 806 512 806C652 806 750 646 756 470C762 322 672 196 512 196Z" ' + st(56) + '/>' +
        '<circle cx="400" cy="428" r="66" fill="' + PAPER + '" ' + st(32) + '/>' +
        '<circle cx="624" cy="428" r="66" fill="' + PAPER + '" ' + st(32) + '/>' +
        '<circle cx="400" cy="428" r="30" fill="' + G + '" stroke="none"/>' +
        '<circle cx="624" cy="428" r="30" fill="' + G + '" stroke="none"/>' +
        '<path d="M512 486L466 566L558 566Z" ' + st(34) + '/>' +
        '<path d="M214 818L810 818" ' + st(52) + '/>';
    }
  };

  window.ICON_SETS = SETS;
  window.ICON_MICRO = MICRO;
  window.renderTile = renderTile;
})();

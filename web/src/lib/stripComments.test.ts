import { describe, expect, it } from 'vitest';
import { familyForPath, stripComments } from './stripComments';

describe('stripComments — JS/TS string safety', () => {
  it('preserves // inside string literals and strips real comments', () => {
    const src = [
      '// leading comment',
      'const url = "https://api.subq.ai/v1//responses"; // trailing comment',
      "const home = 'https://example.com//docs'; /* block */ const n = 1;",
      '/* multi',
      '   line block */',
      'export const x = 2;',
    ].join('\n');
    const out = stripComments(src, 'src/client.ts');
    expect(out).toContain('"https://api.subq.ai/v1//responses"');
    expect(out).toContain("'https://example.com//docs'");
    expect(out).not.toContain('leading comment');
    expect(out).not.toContain('trailing comment');
    expect(out).not.toContain('block */');
    expect(out).toContain('export const x = 2;');
  });

  it('preserves template literals and strips comments inside ${} interpolations', () => {
    const src = 'const s = `keep // this /* and this */ ${value /* drop me */}`; // tail';
    const out = stripComments(src, 'a.ts');
    expect(out).toContain('`keep // this /* and this */ ${value');
    expect(out).not.toContain('drop me');
    expect(out).not.toContain('tail');
  });

  it('does not mistake a regex literal for a comment, but handles division', () => {
    const src = 'const re = /\\/\\//g; // gone\nconst q = a / b / c; // also gone';
    const out = stripComments(src, 'a.js');
    expect(out).toContain('/\\/\\//g');
    expect(out).toContain('a / b / c');
    expect(out).not.toContain('gone');
  });

  it('preserves escaped quotes inside strings', () => {
    const src = 'const s = "don\\"t strip // here"; // strip me';
    const out = stripComments(src, 'a.ts');
    expect(out).toContain('"don\\"t strip // here"');
    expect(out).not.toContain('strip me');
  });
});

describe('stripComments — Python', () => {
  it('preserves # inside strings and triple-quoted blocks', () => {
    const src = [
      '# header comment',
      'note = "# not a comment" # real trailing comment',
      'url = "https://x.dev/#fragment"',
      "text = '''hash # inside",
      '// slashes inside triple quotes stay',
      "'''",
      "apostrophe = \"don't strip # this\" # gone",
    ].join('\n');
    const out = stripComments(src, 'mod.py');
    expect(out).toContain('"# not a comment"');
    expect(out).toContain('"https://x.dev/#fragment"');
    expect(out).toContain("'''hash # inside");
    expect(out).toContain('// slashes inside triple quotes stay');
    expect(out).toContain('"don\'t strip # this"');
    expect(out).not.toContain('real trailing comment');
    expect(out).not.toContain('header comment');
  });

  it('respects raw strings (backslash does not escape the quote)', () => {
    const src = 'path = r"C:\\temp\\" # comment after raw string';
    const out = stripComments(src, 'mod.py');
    expect(out).toContain('r"C:\\temp\\"');
    expect(out).not.toContain('comment after');
  });
});

describe('stripComments — Rust / Go / SQL', () => {
  it('keeps Rust lifetimes, char literals and strings; strips nested blocks', () => {
    const src = [
      "// gone",
      "pub fn render<'a>(layout: &'a Layout) -> &'a str {",
      '    let marker = "// keep";',
      "    let slash = '/';",
      "    let nl = '\\n';",
      '    /* outer /* nested */ still gone */',
      '    marker',
      '}',
    ].join('\n');
    const out = stripComments(src, 'indexer.rs');
    expect(out).toContain("render<'a>(layout: &'a Layout) -> &'a str");
    expect(out).toContain('"// keep"');
    expect(out).toContain("'/'");
    expect(out).toContain("'\\n'");
    expect(out).not.toContain('still gone');
    expect(out).not.toContain('gone');
  });

  it('preserves Go raw string contents across lines', () => {
    const src = 'const q = `SELECT -- keep\nFROM t WHERE x = \'// keep\'` // drop';
    const out = stripComments(src, 'handlers.go');
    expect(out).toContain('SELECT -- keep');
    expect(out).toContain("'// keep'");
    expect(out).not.toContain('drop');
  });

  it('strips SQL -- comments but not -- inside strings', () => {
    const src = "SELECT '-- keep' FROM t; -- drop this\nSELECT 2;";
    const out = stripComments(src, 'q.sql');
    expect(out).toContain("'-- keep'");
    expect(out).not.toContain('drop this');
  });
});

describe('stripComments — Java text blocks / Go raw strings / C++ raw strings', () => {
  it('Java """ text blocks keep // and /* */ verbatim until the closing """', () => {
    const src = [
      'String q = """',
      '  SELECT // keep',
      '  /* keep too */ FROM t',
      '  """; // drop',
      'String t = "x // keep";',
    ].join('\n');
    const out = stripComments(src, 'Main.java');
    expect(out).toContain('SELECT // keep');
    expect(out).toContain('/* keep too */ FROM t');
    expect(out).toContain('"x // keep"');
    expect(out).not.toContain('drop');
  });

  it('has a dedicated go family so backticks are raw strings (no ${} interpolation)', () => {
    expect(familyForPath('main.go')).toBe('go');
    const src = [
      'package main',
      'const s = `raw ${x} trailing \\` // drop',
      'const t = 1 // drop too',
    ].join('\n');
    const out = stripComments(src, 'main.go');
    expect(out).toContain('`raw ${x} trailing \\`');
    expect(out).not.toContain('drop');
  });

  it('C++ raw strings R"delim(…)delim" (incl. u8 prefix) are verbatim', () => {
    const src = [
      'auto a = R"delim(// keep /* keep */)delim"; // drop',
      'auto b = u8R"(raw // keep)";',
      'auto c = R"()"; // drop2',
    ].join('\n');
    const out = stripComments(src, 'x.cpp');
    expect(out).toContain('R"delim(// keep /* keep */)delim"');
    expect(out).toContain('u8R"(raw // keep)"');
    expect(out).not.toContain('drop');
  });
});

describe('stripComments — JS regex heuristic regressions', () => {
  it('accepts a regex literal at start of input and at line start', () => {
    const atStart = stripComments('/^a\\/b$/.test(s); // drop', 'a.ts');
    expect(atStart).toContain('/^a\\/b$/');
    expect(atStart).not.toContain('drop');
    const atLineStart = stripComments('const ok = true;\n  /x\\/y/g.test(s); // drop', 'a.ts');
    expect(atLineStart).toContain('/x\\/y/g');
    expect(atLineStart).not.toContain('drop');
  });

  it('never treats i++ / 2 (or i-- / 2) as a regex, even with a later closing slash', () => {
    const inc = stripComments('let i = 1; i++ / 2; const r = /a/g; // drop', 'a.ts');
    expect(inc).toContain('i++ / 2');
    expect(inc).toContain('/a/g');
    expect(inc).not.toContain('drop');
    const dec = stripComments('let j = 3; j-- / 2; // drop', 'a.ts');
    expect(dec).toContain('j-- / 2');
    expect(dec).not.toContain('drop');
  });
});

describe('stripComments — JSX text', () => {
  it('preserves // and /* */ in JSX text, strips real comments around it', () => {
    const src = 'export const el = <button>{p} // label</button>; // strip me';
    const out = stripComments(src, 'FileTree.tsx');
    expect(out).toContain('{p} // label</button>');
    expect(out).not.toContain('strip me');
  });

  it('strips comments inside {} expressions but resumes JSX text after }', () => {
    const src = 'const a = <div>{/* gone */} text /* keep */ tail</div>; // also gone';
    const out = stripComments(src, 'x.tsx');
    expect(out).toContain('text /* keep */ tail</div>');
    expect(out).not.toContain('/* gone */');
    expect(out).not.toContain('also gone');
  });

  it('nested element inside a JSX expression container keeps its closing tags', () => {
    const src = 'const el = <ul>{items.map(i => (<li key={i}>{i} // keep</li>))}</ul>;';
    const out = stripComments(src, 'List.tsx');
    expect(out).toContain('{items.map(i => (<li key={i}>{i} // keep</li>))}</ul>;');
    expect(out).toContain('</li>');
    expect(out).toContain('</ul>');
  });

  it('two-level nested elements inside an expression keep inner text and closers', () => {
    const src = 'const el = <ul>{items.map(i => (<li key={i}><span>{x} // keep</span></li>))}</ul>;';
    const out = stripComments(src, 'List.tsx');
    expect(out).toContain('<span>{x} // keep</span></li>');
    expect(out).toContain('))}</ul>;');
  });

  it('trailing real comment after a nested JSX element block is still stripped', () => {
    const src =
      'const el = <div>{items.map(i => (<span key={i}>{i} // keep</span>))}</div>; // drop trailing';
    const out = stripComments(src, 'List.tsx');
    expect(out).toContain('{i} // keep</span>))}</div>;');
    expect(out).not.toContain('drop trailing');
  });

  it('self-closing element inside an expression does not disturb the outer depth', () => {
    const src = 'const el = <div>{cond && <span id={i} />} // keep</div>; // drop';
    const out = stripComments(src, 'x.tsx');
    expect(out).toContain('<span id={i} />} // keep</div>;');
    expect(out).not.toContain('drop');
  });

  it('handles JSX in .jsx files too', () => {
    const out = stripComments('const el = <p>hi // not a comment</p>; // real', 'x.jsx');
    expect(out).toContain('<p>hi // not a comment</p>');
    expect(out).not.toContain('real');
  });
});

describe('stripComments — PHP attributes / Rust raw strings / SQL blocks / Ruby / HTML', () => {
  it('PHP 8 attributes #[…] are not stripped as # comments', () => {
    const src = [
      '<?php',
      '#[Route("/api", methods: ["GET"])] // drop',
      'class C { # gone',
      '  public function x(): string { return "# keep"; }',
      '}',
    ].join('\n');
    const out = stripComments(src, 'C.php');
    expect(out).toContain('#[Route("/api"');
    expect(out).toContain('"# keep"');
    expect(out).not.toContain('drop');
    expect(out).not.toContain('gone');
  });

  it('Rust raw strings r"…" r#"…"# r##"…"## and br#"…"# honour the # count', () => {
    const src = [
      'let a = r#"// keep"#; // drop',
      'let b = r"/* keep */";',
      'let c = r##"has "# inside"##; // also drop',
      'let d = br#"bytes // keep"#;',
    ].join('\n');
    const out = stripComments(src, 'x.rs');
    expect(out).toContain('r#"// keep"#');
    expect(out).toContain('r"/* keep */"');
    expect(out).toContain('"has "# inside"##');
    expect(out).toContain('br#"bytes // keep"#');
    expect(out).not.toContain('drop');
  });

  it('SQL /* … */ block comments are stripped, markers inside strings kept', () => {
    const src = "SELECT 1 /* gone */, '-- keep /* keep */'; -- also gone\n/* multi\ngone2 */ SELECT 2;";
    const out = stripComments(src, 'q.sql');
    expect(out).toContain("'-- keep /* keep */'");
    expect(out).toContain('SELECT 2;');
    expect(out).not.toContain('gone');
  });

  it('Ruby =begin/=end at byte 0 is stripped', () => {
    const src = '=begin\ngone comment\n=end\nputs "# keep" # drop';
    const out = stripComments(src, 'x.rb');
    expect(out).toContain('puts "# keep"');
    expect(out).not.toContain('gone comment');
    expect(out).not.toContain('drop');
  });

  it('HTML comments in Vue/Svelte markup are stripped', () => {
    const vue = stripComments('<template><!-- gone --><div>hello</div></template>', 'App.vue');
    expect(vue).toContain('<div>hello</div>');
    expect(vue).not.toContain('gone');
    expect(vue).not.toContain('<!--');
    const svelte = stripComments('<div>\n<!--\ngone\n-->\n<span>x</span>\n</div>', 'App.svelte');
    expect(svelte).toContain('<span>x</span>');
    expect(svelte).not.toContain('gone');
  });
});

describe('stripComments — cleanup', () => {
  it('collapses 3+ blank lines and trims trailing whitespace', () => {
    const src = 'const a = 1;   \n\n\n\n\nconst b = 2;';
    const out = stripComments(src, 'a.ts');
    expect(out).toBe('const a = 1;\n\nconst b = 2;');
  });
});

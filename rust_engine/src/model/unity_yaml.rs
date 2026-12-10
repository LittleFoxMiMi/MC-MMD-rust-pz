//! Clean-room Unity YAML 1.1 parser for `.prefab`, `.mat`, `.meta`, and `.asset` files.
//!
//! Handles Unity's multi-document `--- !u!<classID> &<fileID> [stripped]` framing,
//! block mappings/sequences (including zero-indent `- ` lists under mapping keys),
//! nested flow `{...}` / `[...]` expressions, quoted strings with `\uXXXX` and
//! raw UTF-8 `\xHH` byte escapes, and lossless scalar strings (preserving 32-hex
//! GUIDs like `0000000000000000e000000000000000` without float coercion).

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnityRef {
    pub file_id: i64,
    pub guid: Option<String>,
    pub ref_type: i32,
}

impl UnityRef {
    pub fn is_null(&self) -> bool {
        self.file_id == 0 && self.guid.is_none()
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum YamlValue {
    Null,
    Scalar(String),
    Seq(Vec<YamlValue>),
    Map(Vec<(String, YamlValue)>),
}

impl YamlValue {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            YamlValue::Scalar(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_i64(&self) -> Option<i64> {
        self.as_str()?.trim().parse::<i64>().ok()
    }

    pub fn as_f64(&self) -> Option<f64> {
        self.as_str()?.trim().parse::<f64>().ok()
    }

    pub fn as_f32(&self) -> Option<f32> {
        let v = self.as_f64()? as f32;
        v.is_finite().then_some(v)
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self.as_str()?.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" | "on" => Some(true),
            "0" | "false" | "no" | "off" => Some(false),
            _ => None,
        }
    }

    pub fn as_seq(&self) -> Option<&[YamlValue]> {
        match self {
            YamlValue::Seq(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    pub fn as_map(&self) -> Option<&[(String, YamlValue)]> {
        match self {
            YamlValue::Map(m) => Some(m.as_slice()),
            _ => None,
        }
    }

    pub fn get(&self, key: &str) -> Option<&YamlValue> {
        self.as_map()?
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v)
    }

    pub fn get_str(&self, key: &str) -> Option<&str> {
        self.get(key)?.as_str()
    }

    pub fn get_i64(&self, key: &str) -> Option<i64> {
        self.get(key)?.as_i64()
    }

    pub fn get_f32(&self, key: &str) -> Option<f32> {
        self.get(key)?.as_f32()
    }

    pub fn get_bool(&self, key: &str) -> Option<bool> {
        self.get(key)?.as_bool()
    }

    pub fn as_unity_ref(&self) -> Option<UnityRef> {
        let map = self.as_map()?;
        let file_id = map
            .iter()
            .find(|(k, _)| k == "fileID")
            .and_then(|(_, v)| v.as_i64())?;
        let guid = map
            .iter()
            .find(|(k, _)| k == "guid")
            .and_then(|(_, v)| v.as_str())
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty());
        let ref_type = map
            .iter()
            .find(|(k, _)| k == "type")
            .and_then(|(_, v)| v.as_i64())
            .unwrap_or(0) as i32;
        Some(UnityRef {
            file_id,
            guid,
            ref_type,
        })
    }

    pub fn as_rgba(&self) -> Option<[f32; 4]> {
        let r = self.get_f32("r")?;
        let g = self.get_f32("g")?;
        let b = self.get_f32("b")?;
        let a = self.get_f32("a").unwrap_or(1.0);
        Some([r, g, b, a])
    }

    pub fn as_vec3(&self) -> Option<[f32; 3]> {
        let x = self.get_f32("x")?;
        let y = self.get_f32("y")?;
        let z = self.get_f32("z")?;
        Some([x, y, z])
    }
}

#[derive(Clone, Debug)]
pub struct UnityDocument {
    pub class_id: i32,
    pub file_id: i64,
    pub stripped: bool,
    pub type_name: String,
    pub body: YamlValue,
}

/// Parse a Unity multi-document YAML file (`.prefab`, `.mat`, `.asset`, `.unity`).
pub fn parse_unity_documents(input: &str) -> Vec<UnityDocument> {
    let text = input.strip_prefix('\u{feff}').unwrap_or(input);
    let mut docs = Vec::new();
    let mut cur_class_id: i32 = 0;
    let mut cur_file_id: i64 = 0;
    let mut cur_stripped = false;
    let mut has_header = false;
    let mut buf: Vec<&str> = Vec::new();

    let flush = |docs: &mut Vec<UnityDocument>,
                 class_id: i32,
                 file_id: i64,
                 stripped: bool,
                 lines: &mut Vec<&str>| {
        if lines.is_empty() {
            return;
        }
        let val = parse_lines(lines);
        lines.clear();
        let (type_name, body) = match val {
            YamlValue::Map(mut entries) if entries.len() == 1 => {
                let (k, v) = entries.remove(0);
                (k, v)
            }
            other => (String::new(), other),
        };
        docs.push(UnityDocument {
            class_id,
            file_id,
            stripped,
            type_name,
            body,
        });
    };

    for raw_line in text.lines() {
        let line = raw_line.trim_end_matches('\r');
        if let Some(rest) = line.strip_prefix("---") {
            if has_header || !buf.is_empty() {
                flush(&mut docs, cur_class_id, cur_file_id, cur_stripped, &mut buf);
            }
            let (cid, fid, stripped) = parse_doc_header(rest);
            cur_class_id = cid;
            cur_file_id = fid;
            cur_stripped = stripped;
            has_header = true;
            continue;
        }
        if !has_header && (line.starts_with('%') || line.trim().is_empty()) {
            continue;
        }
        buf.push(line);
    }

    if has_header || !buf.is_empty() {
        flush(&mut docs, cur_class_id, cur_file_id, cur_stripped, &mut buf);
    }
    docs
}

/// Parse a single-document YAML file such as a Unity `.meta` file.
pub fn parse_yaml_single(input: &str) -> YamlValue {
    let text = input.strip_prefix('\u{feff}').unwrap_or(input);
    let lines: Vec<&str> = text
        .lines()
        .map(|l| l.trim_end_matches('\r'))
        .filter(|l| !l.starts_with('%') && !l.starts_with("---"))
        .collect();
    parse_lines(&lines)
}

fn parse_doc_header(rest: &str) -> (i32, i64, bool) {
    let mut class_id = 0i32;
    let mut file_id = 0i64;
    let mut stripped = false;
    for tok in rest.split_whitespace() {
        if let Some(cid) = tok.strip_prefix("!u!") {
            class_id = cid.parse().unwrap_or(0);
        } else if let Some(fid) = tok.strip_prefix('&') {
            file_id = fid.parse().unwrap_or(0);
        } else if tok == "stripped" {
            stripped = true;
        }
    }
    (class_id, file_id, stripped)
}

struct Line<'a> {
    indent: usize,
    text: &'a str,
}

fn parse_lines(raw_lines: &[&str]) -> YamlValue {
    let mut lines = Vec::with_capacity(raw_lines.len());
    for &raw in raw_lines {
        let stripped = strip_line_comment(raw);
        let trimmed = stripped.trim_end();
        if trimmed.trim().is_empty() {
            continue;
        }
        let indent = trimmed.bytes().take_while(|&b| b == b' ').count();
        lines.push(Line {
            indent,
            text: &trimmed[indent..],
        });
    }
    if lines.is_empty() {
        return YamlValue::Null;
    }
    let mut idx = 0usize;
    let base_indent = lines[0].indent;
    parse_block(&lines, &mut idx, base_indent)
}

fn parse_block(lines: &[Line<'_>], idx: &mut usize, min_indent: usize) -> YamlValue {
    if *idx >= lines.len() || lines[*idx].indent < min_indent {
        return YamlValue::Null;
    }
    let cur = &lines[*idx];
    if is_seq_item(cur.text) {
        parse_seq(lines, idx, cur.indent)
    } else if find_mapping_colon(cur.text).is_some() {
        parse_map(lines, idx, cur.indent)
    } else {
        let val = parse_inline_value(cur.text, lines, idx, cur.indent);
        val
    }
}

fn is_seq_item(s: &str) -> bool {
    s == "-" || s.starts_with("- ")
}

fn parse_seq(lines: &[Line<'_>], idx: &mut usize, seq_indent: usize) -> YamlValue {
    let mut items = Vec::new();
    while *idx < lines.len() {
        let line = &lines[*idx];
        if line.indent != seq_indent || !is_seq_item(line.text) {
            break;
        }
        let after_dash = if line.text == "-" {
            ""
        } else {
            line.text[2..].trim_start()
        };
        let item_content_indent = if line.text == "-" {
            seq_indent + 2
        } else {
            seq_indent + (line.text.len() - after_dash.len())
        };
        *idx += 1;

        if after_dash.is_empty() {
            if *idx < lines.len() && lines[*idx].indent > seq_indent {
                let child_indent = lines[*idx].indent;
                items.push(parse_block(lines, idx, child_indent));
            } else {
                items.push(YamlValue::Null);
            }
        } else if let Some(colon_pos) = find_mapping_colon(after_dash) {
            // Inline mapping starting on the `- ` line, possibly followed by sibling keys
            // at `item_content_indent` (e.g. `- target: {...}\n  propertyPath: ...`).
            let key = unquote_scalar(after_dash[..colon_pos].trim());
            let rest = after_dash[colon_pos + 1..].trim_start();
            let first_val = if rest.is_empty() {
                if *idx < lines.len() && lines[*idx].indent > item_content_indent {
                    let child_indent = lines[*idx].indent;
                    parse_block(lines, idx, child_indent)
                } else if *idx < lines.len()
                    && lines[*idx].indent == item_content_indent
                    && is_seq_item(lines[*idx].text)
                {
                    parse_seq(lines, idx, item_content_indent)
                } else {
                    YamlValue::Null
                }
            } else {
                parse_value_with_continuations(rest, lines, idx, item_content_indent)
            };

            let mut entries = vec![(key, first_val)];
            while *idx < lines.len() && lines[*idx].indent == item_content_indent {
                if is_seq_item(lines[*idx].text) {
                    break;
                }
                let Some(cp) = find_mapping_colon(lines[*idx].text) else {
                    break;
                };
                let k = unquote_scalar(lines[*idx].text[..cp].trim());
                let r = lines[*idx].text[cp + 1..].trim_start();
                *idx += 1;
                let v = parse_map_entry_value(r, lines, idx, item_content_indent);
                entries.push((k, v));
            }
            items.push(YamlValue::Map(entries));
        } else {
            let val = parse_value_with_continuations(after_dash, lines, idx, item_content_indent);
            items.push(val);
        }
    }
    YamlValue::Seq(items)
}

fn parse_map(lines: &[Line<'_>], idx: &mut usize, map_indent: usize) -> YamlValue {
    let mut entries = Vec::new();
    while *idx < lines.len() {
        let line = &lines[*idx];
        if line.indent != map_indent {
            break;
        }
        if is_seq_item(line.text) {
            break;
        }
        let Some(colon_pos) = find_mapping_colon(line.text) else {
            break;
        };
        let key = unquote_scalar(line.text[..colon_pos].trim());
        let rest = line.text[colon_pos + 1..].trim_start();
        *idx += 1;
        let val = parse_map_entry_value(rest, lines, idx, map_indent);
        entries.push((key, val));
    }
    YamlValue::Map(entries)
}

fn parse_map_entry_value(
    rest: &str,
    lines: &[Line<'_>],
    idx: &mut usize,
    parent_indent: usize,
) -> YamlValue {
    if rest.is_empty() {
        if *idx < lines.len() {
            let next = &lines[*idx];
            if next.indent > parent_indent {
                let child_indent = next.indent;
                return parse_block(lines, idx, child_indent);
            }
            // YAML 1.1 allows block sequence `- ` at the same indent as its mapping key.
            if next.indent == parent_indent && is_seq_item(next.text) {
                return parse_seq(lines, idx, parent_indent);
            }
        }
        YamlValue::Null
    } else {
        parse_value_with_continuations(rest, lines, idx, parent_indent)
    }
}

fn parse_inline_value(
    text: &str,
    lines: &[Line<'_>],
    idx: &mut usize,
    indent: usize,
) -> YamlValue {
    *idx += 1;
    parse_value_with_continuations(text, lines, idx, indent)
}

fn parse_value_with_continuations(
    first: &str,
    lines: &[Line<'_>],
    idx: &mut usize,
    parent_indent: usize,
) -> YamlValue {
    let trimmed = first.trim();
    if trimmed.starts_with('{') || trimmed.starts_with('[') {
        let mut combined = trimmed.to_string();
        while !flow_balanced(&combined) && *idx < lines.len() && lines[*idx].indent > parent_indent {
            combined.push(' ');
            combined.push_str(lines[*idx].text);
            *idx += 1;
        }
        let mut cursor = FlowCursor::new(&combined);
        return cursor.parse_value();
    }
    if trimmed.starts_with('"') || trimmed.starts_with('\'') {
        let quote = trimmed.as_bytes()[0];
        let mut combined = trimmed.to_string();
        while !quote_closed(&combined, quote)
            && *idx < lines.len()
            && lines[*idx].indent > parent_indent
        {
            combined.push(' ');
            combined.push_str(lines[*idx].text);
            *idx += 1;
        }
        return YamlValue::Scalar(unquote_scalar(&combined));
    }

    // Plain scalar, possibly wrapped across indented continuation lines (e.g. long Unity hex strings or names).
    let mut combined = trimmed.to_string();
    while *idx < lines.len() && lines[*idx].indent > parent_indent {
        let next = lines[*idx].text;
        if is_seq_item(next) || find_mapping_colon(next).is_some() {
            break;
        }
        combined.push(' ');
        combined.push_str(next.trim());
        *idx += 1;
    }
    if combined.is_empty() || combined == "~" || combined == "null" {
        YamlValue::Null
    } else {
        YamlValue::Scalar(combined)
    }
}

fn quote_closed(s: &str, quote: u8) -> bool {
    let bytes = s.as_bytes();
    if bytes.len() < 2 || bytes[0] != quote {
        return false;
    }
    if quote == b'\'' {
        // Single-quoted string ends at an unpaired trailing `'`
        let mut i = 1;
        while i < bytes.len() {
            if bytes[i] == b'\'' {
                if i + 1 < bytes.len() && bytes[i + 1] == b'\'' {
                    i += 2;
                    continue;
                }
                return i == bytes.len() - 1;
            }
            i += 1;
        }
        false
    } else {
        let mut i = 1;
        while i < bytes.len() {
            if bytes[i] == b'\\' {
                i += 2;
                continue;
            }
            if bytes[i] == b'"' {
                return i == bytes.len() - 1;
            }
            i += 1;
        }
        false
    }
}

fn flow_balanced(s: &str) -> bool {
    let mut depth = 0i32;
    let bytes = s.as_bytes();
    let mut i = 0;
    let mut in_single = false;
    let mut in_double = false;
    while i < bytes.len() {
        let b = bytes[i];
        if in_single {
            if b == b'\'' {
                if i + 1 < bytes.len() && bytes[i + 1] == b'\'' {
                    i += 2;
                    continue;
                }
                in_single = false;
            }
        } else if in_double {
            if b == b'\\' {
                i += 2;
                continue;
            }
            if b == b'"' {
                in_double = false;
            }
        } else {
            match b {
                b'\'' => in_single = true,
                b'"' => in_double = true,
                b'{' | b'[' => depth += 1,
                b'}' | b']' => depth -= 1,
                _ => {}
            }
        }
        i += 1;
    }
    depth <= 0 && !in_single && !in_double
}

/// Find the mapping key/value separator `:` outside quotes and flow brackets.
fn find_mapping_colon(s: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    let mut i = 0;
    let mut in_single = false;
    let mut in_double = false;
    let mut flow_depth = 0i32;
    while i < bytes.len() {
        let b = bytes[i];
        if in_single {
            if b == b'\'' {
                if i + 1 < bytes.len() && bytes[i + 1] == b'\'' {
                    i += 2;
                    continue;
                }
                in_single = false;
            }
        } else if in_double {
            if b == b'\\' {
                i += 2;
                continue;
            }
            if b == b'"' {
                in_double = false;
            }
        } else {
            match b {
                b'\'' if i == 0 => in_single = true,
                b'"' if i == 0 => in_double = true,
                b'{' | b'[' => flow_depth += 1,
                b'}' | b']' => flow_depth = (flow_depth - 1).max(0),
                b':' if flow_depth == 0 => {
                    if i + 1 == bytes.len() || bytes[i + 1] == b' ' || bytes[i + 1] == b'\t' {
                        return Some(i);
                    }
                }
                _ => {}
            }
        }
        i += 1;
    }
    None
}

fn strip_line_comment(raw: &str) -> &str {
    let bytes = raw.as_bytes();
    let mut i = 0;
    let mut in_single = false;
    let mut in_double = false;
    while i < bytes.len() {
        let b = bytes[i];
        if in_single {
            if b == b'\'' {
                if i + 1 < bytes.len() && bytes[i + 1] == b'\'' {
                    i += 2;
                    continue;
                }
                in_single = false;
            }
        } else if in_double {
            if b == b'\\' {
                i += 2;
                continue;
            }
            if b == b'"' {
                in_double = false;
            }
        } else {
            match b {
                b'\'' => in_single = true,
                b'"' => in_double = true,
                b'#' if i == 0 || bytes[i - 1] == b' ' || bytes[i - 1] == b'\t' => {
                    return &raw[..i];
                }
                _ => {}
            }
        }
        i += 1;
    }
    raw
}

/// Unquote YAML single/double-quoted scalars, handling `\uXXXX`, `\UXXXXXXXX`,
/// and Unity libyaml's UTF-8 byte escape sequences (`\xE3\x81\x82`).
pub fn unquote_scalar(raw: &str) -> String {
    let s = raw.trim();
    if s.len() >= 2 && s.starts_with('\'') && s.ends_with('\'') {
        return s[1..s.len() - 1].replace("''", "'");
    }
    if s.len() >= 2 && s.starts_with('"') && s.ends_with('"') {
        let inner = &s[1..s.len() - 1];
        let bytes = inner.as_bytes();
        let mut out = String::with_capacity(inner.len());
        let mut raw_bytes: Vec<u8> = Vec::new();
        let flush_raw = |raw_bytes: &mut Vec<u8>, out: &mut String| {
            if !raw_bytes.is_empty() {
                out.push_str(&String::from_utf8_lossy(raw_bytes));
                raw_bytes.clear();
            }
        };
        let mut i = 0;
        while i < bytes.len() {
            if bytes[i] == b'\\' && i + 1 < bytes.len() {
                let esc = bytes[i + 1];
                if esc == b'x' && i + 3 < bytes.len() {
                    if let Ok(byte) = u8::from_str_radix(&inner[i + 2..i + 4], 16) {
                        raw_bytes.push(byte);
                        i += 4;
                        continue;
                    }
                }
                flush_raw(&mut raw_bytes, &mut out);
                match esc {
                    b'"' => { out.push('"'); i += 2; }
                    b'\\' => { out.push('\\'); i += 2; }
                    b'/' => { out.push('/'); i += 2; }
                    b'n' => { out.push('\n'); i += 2; }
                    b'r' => { out.push('\r'); i += 2; }
                    b't' => { out.push('\t'); i += 2; }
                    b'0' => { out.push('\0'); i += 2; }
                    b'u' if i + 5 < bytes.len() => {
                        if let Ok(cp) = u32::from_str_radix(&inner[i + 2..i + 6], 16) {
                            if let Some(ch) = char::from_u32(cp) {
                                out.push(ch);
                                i += 6;
                                continue;
                            }
                        }
                        out.push('\\');
                        i += 1;
                    }
                    b'U' if i + 9 < bytes.len() => {
                        if let Ok(cp) = u32::from_str_radix(&inner[i + 2..i + 10], 16) {
                            if let Some(ch) = char::from_u32(cp) {
                                out.push(ch);
                                i += 10;
                                continue;
                            }
                        }
                        out.push('\\');
                        i += 1;
                    }
                    _ => {
                        out.push(esc as char);
                        i += 2;
                    }
                }
            } else {
                flush_raw(&mut raw_bytes, &mut out);
                let ch = inner[i..].chars().next().unwrap();
                out.push(ch);
                i += ch.len_utf8();
            }
        }
        flush_raw(&mut raw_bytes, &mut out);
        return out;
    }
    s.to_string()
}

struct FlowCursor<'a> {
    s: &'a str,
    pos: usize,
}

impl<'a> FlowCursor<'a> {
    fn new(s: &'a str) -> Self {
        Self { s, pos: 0 }
    }

    fn skip_ws(&mut self) {
        let bytes = self.s.as_bytes();
        while self.pos < bytes.len()
            && matches!(bytes[self.pos], b' ' | b'\t' | b'\r' | b'\n')
        {
            self.pos += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.s.as_bytes().get(self.pos).copied()
    }

    fn parse_value(&mut self) -> YamlValue {
        self.skip_ws();
        match self.peek() {
            Some(b'{') => self.parse_map(),
            Some(b'[') => self.parse_seq(),
            Some(b'"') | Some(b'\'') => YamlValue::Scalar(self.parse_quoted()),
            Some(_) => {
                let raw = self.parse_plain(&[b',', b'}', b']']);
                let t = raw.trim();
                if t.is_empty() || t == "~" || t == "null" {
                    YamlValue::Null
                } else {
                    YamlValue::Scalar(t.to_string())
                }
            }
            None => YamlValue::Null,
        }
    }

    fn parse_map(&mut self) -> YamlValue {
        self.pos += 1; // '{'
        let mut entries = Vec::new();
        loop {
            self.skip_ws();
            match self.peek() {
                None => break,
                Some(b'}') => {
                    self.pos += 1;
                    break;
                }
                Some(b',') => {
                    self.pos += 1;
                    continue;
                }
                _ => {}
            }
            let key = match self.peek() {
                Some(b'"') | Some(b'\'') => self.parse_quoted(),
                _ => self.parse_plain(&[b':', b',', b'}']).trim().to_string(),
            };
            self.skip_ws();
            if self.peek() == Some(b':') {
                self.pos += 1;
            }
            let val = self.parse_value();
            if !key.is_empty() {
                entries.push((key, val));
            }
        }
        YamlValue::Map(entries)
    }

    fn parse_seq(&mut self) -> YamlValue {
        self.pos += 1; // '['
        let mut items = Vec::new();
        loop {
            self.skip_ws();
            match self.peek() {
                None => break,
                Some(b']') => {
                    self.pos += 1;
                    break;
                }
                Some(b',') => {
                    self.pos += 1;
                    continue;
                }
                _ => {}
            }
            items.push(self.parse_value());
        }
        YamlValue::Seq(items)
    }

    fn parse_quoted(&mut self) -> String {
        let quote = self.peek().unwrap();
        let start = self.pos;
        self.pos += 1;
        let bytes = self.s.as_bytes();
        while self.pos < bytes.len() {
            let b = bytes[self.pos];
            if quote == b'\'' {
                if b == b'\'' {
                    if self.pos + 1 < bytes.len() && bytes[self.pos + 1] == b'\'' {
                        self.pos += 2;
                        continue;
                    }
                    self.pos += 1;
                    break;
                }
            } else {
                if b == b'\\' {
                    self.pos = (self.pos + 2).min(bytes.len());
                    continue;
                }
                if b == b'"' {
                    self.pos += 1;
                    break;
                }
            }
            self.pos += 1;
        }
        unquote_scalar(&self.s[start..self.pos])
    }

    fn parse_plain(&mut self, stops: &[u8]) -> &'a str {
        let start = self.pos;
        let bytes = self.s.as_bytes();
        while self.pos < bytes.len() && !stops.contains(&bytes[self.pos]) {
            self.pos += 1;
        }
        &self.s[start..self.pos]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_unity_prefab_and_material_yaml() {
        let sample = r#"%YAML 1.1
%TAG !u! tag:unity3d.com,2011:
--- !u!1 &100 stripped
GameObject:
  m_CorrespondingSourceObject: {fileID: -8679921383154817045, guid: 0000000000000000e000000000000000, type: 3}
--- !u!1001 &200
PrefabInstance:
  m_Modification:
    m_Modifications:
    - target: {fileID: 12345, guid: abcdef0123456789abcdef0123456789, type: 3}
      propertyPath: m_IsActive
      value: 0
      objectReference: {fileID: 0}
    - target: {fileID: 67890, guid: abcdef0123456789abcdef0123456789, type: 3}
      propertyPath: m_Name
      value: "\xE3\x81\x82"
      objectReference: {fileID: 0}
"#;
        let docs = parse_unity_documents(sample);
        assert_eq!(docs.len(), 2);
        assert!(docs[0].stripped);
        assert_eq!(docs[0].class_id, 1);
        assert_eq!(docs[0].file_id, 100);
        let cso = docs[0]
            .body
            .get("m_CorrespondingSourceObject")
            .unwrap()
            .as_unity_ref()
            .unwrap();
        assert_eq!(cso.file_id, -8679921383154817045);
        assert_eq!(
            cso.guid.as_deref(),
            Some("0000000000000000e000000000000000")
        );

        let mods = docs[1]
            .body
            .get("m_Modification")
            .unwrap()
            .get("m_Modifications")
            .unwrap()
            .as_seq()
            .unwrap();
        assert_eq!(mods.len(), 2);
        assert_eq!(mods[0].get_str("propertyPath"), Some("m_IsActive"));
        assert_eq!(mods[0].get_i64("value"), Some(0));
        assert_eq!(mods[1].get_str("value"), Some("あ"));
    }

    #[test]
    fn parses_unity_material_saved_properties() {
        let mat = r#"%YAML 1.1
--- !u!21 &2100000
Material:
  m_Name: TestMat
  m_Shader: {fileID: 4800000, guid: 11112222333344445555666677778888, type: 3}
  m_CustomRenderQueue: 2450
  m_SavedProperties:
    m_TexEnvs:
    - _MainTex:
        m_Texture: {fileID: 2800000, guid: aaaabbbbccccddddeeeeffff00001111, type: 3}
        m_Scale: {x: 1, y: 1}
        m_Offset: {x: 0, y: 0}
    m_Floats:
    - _AlphaMaskMode: 1
    - _AlphaMaskValue: 0.068
    m_Colors:
    - _ShadowColor: {r: 0.9, g: 0.8, b: 0.82, a: 1}
"#;
        let docs = parse_unity_documents(mat);
        assert_eq!(docs.len(), 1);
        let sp = docs[0].body.get("m_SavedProperties").unwrap();
        let texs = sp.get("m_TexEnvs").unwrap().as_seq().unwrap();
        let main_tex = texs[0].get("_MainTex").unwrap().get("m_Texture").unwrap().as_unity_ref().unwrap();
        assert_eq!(main_tex.guid.as_deref(), Some("aaaabbbbccccddddeeeeffff00001111"));
        let floats = sp.get("m_Floats").unwrap().as_seq().unwrap();
        assert_eq!(floats[0].get_f32("_AlphaMaskMode"), Some(1.0));
        assert!((floats[1].get_f32("_AlphaMaskValue").unwrap() - 0.068).abs() < 1e-5);
        let colors = sp.get("m_Colors").unwrap().as_seq().unwrap();
        assert_eq!(colors[0].get("_ShadowColor").unwrap().as_rgba(), Some([0.9, 0.8, 0.82, 1.0]));
    }
}

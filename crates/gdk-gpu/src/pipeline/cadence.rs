//! Experimental, explicit opt-in cadence for persistent compute work.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Cadence {
    period: u32,
    phase: u32,
}

impl Cadence {
    #[cfg(all(windows, test))]
    pub(crate) fn for_test(period: u32, phase: u32) -> Self {
        Self { period, phase }
    }


    pub(crate) fn runs(self, frame: u64) -> bool {
        // No frame waits observed: do not guess a frame boundary.
        frame == 0 || frame % u64::from(self.period) == u64::from(self.phase)
    }
}

#[derive(Debug)]
enum Matcher {
    Prefix(String),
    Contains(String),
}

#[derive(Debug)]
struct Rule {
    matcher: Matcher,
    period: u32,
    phase: Option<u32>,
}

fn parse(value: &str) -> Vec<Rule> {
    value
        .split([',', '\n', '\r'])
        .filter_map(|part| {
            let clean = part.split('#').next()?.trim();
            let mut fields = clean.split(':').map(str::trim);
            let pattern = fields.next()?;
            if pattern.is_empty() {
                return None;
            }
            let period: u32 = fields.next()?.parse().ok()?;
            if period < 2 {
                return None;
            }
            let phase = match fields.next() {
                None => None,
                Some(raw) => Some(raw.parse::<u32>().ok()? % period),
            };
            if fields.next().is_some() {
                return None;
            }
            let matcher = if let Some(sub) = pattern.strip_prefix('*') {
                let sub = sub.trim();
                if sub.is_empty() {
                    return None;
                }
                Matcher::Contains(sub.to_owned())
            } else {
                Matcher::Prefix(pattern.to_owned())
            };
            Some(Rule {
                matcher,
                period,
                phase,
            })
        })
        .collect()
}

fn select(rules: &[Rule], hash: &str, name: Option<&str>) -> Option<Cadence> {
    let rule = rules.iter().find(|rule| match &rule.matcher {
        Matcher::Prefix(prefix) => name.is_some_and(|n| n.starts_with(prefix)),
        Matcher::Contains(sub) => name.is_some_and(|n| n.contains(sub)),
    })?;
    let phase = rule.phase.unwrap_or_else(|| {
        hash.get(..8)
            .and_then(|h| u32::from_str_radix(h, 16).ok())
            .unwrap_or(0)
            % rule.period
    });
    Some(Cadence {
        period: rule.period,
        phase,
    })
}

/// Append submitted words, dropping only the marked command spans for this frame.
pub(crate) fn append_for_frame(
    words: &[u64],
    spans: &[(std::ops::Range<usize>, Cadence)],
    out: &mut Vec<u64>,
    frame: impl FnOnce() -> u64,
) {
    if spans.is_empty() {
        out.extend_from_slice(words);
        return;
    }
    let frame = frame();
    let mut at = 0;
    for (span, cadence) in spans {
        if !cadence.runs(frame) {
            out.extend_from_slice(&words[at..span.start]);
            at = span.end;
        }
    }
    out.extend_from_slice(&words[at..]);
}

#[cfg(windows)]
pub(super) fn for_shader(stage: &str, hash: &str, bytes: &[u8]) -> Option<Cadence> {
    if stage != "compute" {
        return None;
    }
    static RULES: std::sync::OnceLock<Vec<Rule>> = std::sync::OnceLock::new();
    let rules = RULES.get_or_init(|| {
        let value = std::env::var("MACBOX_RATE_PREFIXES").unwrap_or_default();
        let rules = parse(&value);
        if !rules.is_empty() {
            tracing::warn!(
                rules = rules.len(),
                "experimental Metal compute cadence enabled"
            );
        }
        rules
    });
    if rules.is_empty() {
        return None;
    }
    let name = crate::snap::extract_shader_name(bytes);
    select(rules, hash, name.as_deref())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cadence_parsing_and_matching_are_opt_in() {
        let hash = format!("{:016x}", 42u64 << 32);
        assert_eq!(select(&parse(""), &hash, Some("CacheUpdate")), None);
        let rules =
            parse(" Cache:4:5, *Bake:3 # note\n Other:4\n invalid:0, *:4, X:4:bad, Y:4:0:1 ");
        assert_eq!(rules.len(), 3);
        assert_eq!(
            select(&rules, &hash, Some("CacheBake")),
            Some(Cadence {
                period: 4,
                phase: 1
            })
        );
        assert_eq!(
            select(&rules, &hash, Some("FilterBake")),
            Some(Cadence {
                period: 3,
                phase: 0
            })
        );
        assert_eq!(select(&rules, &hash, None), None);
        assert_eq!(
            select(&rules, &hash, Some("Other")),
            Some(Cadence {
                period: 4,
                phase: 2
            })
        );
    }

    #[test]
    fn cadence_changes_across_submissions_of_the_same_work() {
        let cadence = select(&parse("Cache:3:1"), "", Some("Cache")).unwrap();
        let frames: Vec<_> = (0..=8).filter(|&frame| cadence.runs(frame)).collect();
        assert_eq!(frames, [0, 1, 4, 7]);
        assert!(cadence.runs(4)); // Multiple submissions in one frame agree.
    }

    #[test]
    fn cadence_filters_only_marked_spans_without_mutating_recording() {
        let words = [10, 20, 21, 30, 40, 41, 50];
        let spans = [
            (
                1..3,
                Cadence {
                    period: 2,
                    phase: 0,
                },
            ),
            (
                4..6,
                Cadence {
                    period: 2,
                    phase: 1,
                },
            ),
        ];
        for (frame, expected) in [(1, [10, 30, 40, 41, 50]), (2, [10, 20, 21, 30, 50])] {
            let mut batch = vec![0];
            append_for_frame(&words, &spans, &mut batch, || frame);
            assert_eq!(batch[0], 0);
            assert_eq!(batch[1..], expected);
        }
        let mut unchanged = vec![];
        append_for_frame(&words, &[], &mut unchanged, || {
            panic!("unset cadence must not read frame")
        });
        assert_eq!(unchanged, words);
    }
}

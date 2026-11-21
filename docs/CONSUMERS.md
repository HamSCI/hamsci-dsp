# Consumers and de-duplication status

superdarn-sounder consumes `timing`, `geometry`, and `propagation`. The existing
clients (hf-timestd, codar-sounder, hf-tec, wspr-recorder) still carry local
copies of the extracted code (great-circle ×17 in hf-timestd, codar `invert`/
`scintillation`, hf-tec `detect`/`coherent`); they are migrated onto this library
**opportunistically** as each module is next touched.

Suite developers pin hamsci-dsp editable from a sibling checkout, so a `git pull`
takes effect with no reinstall:

```toml
# in a consumer's pyproject.toml
[tool.uv.sources]
hamsci-dsp = { path = "../hamsci-dsp", editable = true }
```

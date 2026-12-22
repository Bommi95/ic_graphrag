import xml.etree.ElementTree as ET
from europepmc import EuropePMCIngestion

xml = """
<body>
  <p>A paragraph directly in the body.</p>
  <sec>
    <title>Methods</title>
    <p>Methods overview.</p>
    <sec>
      <title>Participants</title>
      <p>We recruited 40 women.</p>
    </sec>
    <sec>
      <title>Statistics</title>
      <p>We used t-tests.</p>
      <sec>
        <title>Software</title>
        <p>R version 4.3.</p>
      </sec>
    </sec>
  </sec>
  <sec>
    <title>Results</title>
    <p>Pain scores fell.</p>
  </sec>
</body>
"""

parser = EuropePMCIngestion()

def collect_sections_traced(element, path, sections, depth=0):
    indent = "    " * depth
    print(f"{indent}-> called with path={path}")

    own = parser._own_paragraphs(element)
    if own:
        print(f"{indent}   own paragraphs: {own}")
        sections.append({"path": path, "heading": " > ".join(path), "paragraphs": own})

    for child in element:
        if child.tag == "sec":
            title = child.find("title").text
            collect_sections_traced(child, path + [title], sections, depth + 1)

    print(f"{indent}<- done with path={path}")

sections = []
collect_sections_traced(ET.fromstring(xml), [], sections)

print("\nFinal result:")
for s in sections:
    print(f"  {s['heading'] or '(body)':35} {s['paragraphs']}")

// Nodus - compact per-file export of a batched Joern CPG (src/data_prep/joern_export.sc).
//
// Called by cpg_extractor.py:   joern --script joern_export.sc --param cpgFile=... --param mapFile=...
//
// mapFile: one "<source path as Joern sees it>\t<destination directory>" line per file.
// For each FILE node listed there, the file's nodes are the FILE node plus every AST descendant of
// its NAMESPACE_BLOCK (so external stubs such as <operator>.assignment and their parameters, TYPE
// nodes and other cross-file bookkeeping are excluded), and the file's edges are all relations
// between two of those nodes, minus the ones the schema drops (src/common/cpg_schema.py).
// Writes <dest>/export.json  {"nodes": [...], "edges": [...]}  (read by graph_converter.parse_graphson);
// cpg_extractor.py then adds nodus_meta.json and moves the directory into place.

import java.nio.file.{Files, Paths}
import java.nio.charset.StandardCharsets
import scala.jdk.CollectionConverters.*

val DroppedNodes = Set(
  "META_DATA", "NAMESPACE", "TYPE", "BINDING", "METHOD_PARAMETER_OUT", "TYPE_PARAMETER",
  "TYPE_ARGUMENT", "CONFIG_FILE", "TAG", "TAG_NODE_PAIR", "COMMENT", "ANNOTATION",
  "ANNOTATION_LITERAL", "ANNOTATION_PARAMETER", "ANNOTATION_PARAMETER_ASSIGN", "ARRAY_INITIALIZER",
  "FINDING", "KEY_VALUE_PAIR", "LOCATION", "IMPORT", "DEPENDENCY", "CLOSURE_BINDING")
val DroppedEdges = Set(
  "EVAL_TYPE", "CONTAINS", "DOMINATE", "POST_DOMINATE", "SOURCE_FILE", "BINDS", "BINDS_TO",
  "INHERITS_FROM", "PARAMETER_LINK", "ALIAS_OF", "TAGGED_BY", "IMPORTS", "IS_CALL_FOR_IMPORT",
  "CAPTURE", "CAPTURED_BY", "POINTS_TO")

def esc(s: String): String = {
  val b = new StringBuilder(s.length + 8)
  b.append('"')
  s.foreach {
    case '"'  => b.append("\\\"")
    case '\\' => b.append("\\\\")
    case '\n' => b.append("\\n")
    case '\r' => b.append("\\r")
    case '\t' => b.append("\\t")
    case c if c < ' ' => b.append(f"\\u${c.toInt}%04x")
    case c => b.append(c)
  }
  b.append('"').toString
}

def prop(n: flatgraph.GNode, key: String): Option[Any] =
  Option(n.propertiesMap.get(key)).filter(v => v != null && v.toString.nonEmpty)

@main def exec(cpgFile: String, mapFile: String) = {
  importCpg(cpgFile)
  val wanted: Map[String, String] = Files.readAllLines(Paths.get(mapFile), StandardCharsets.UTF_8).asScala
    .filter(_.contains("\t")).map { l => val i = l.indexOf('\t'); l.substring(0, i) -> l.substring(i + 1) }.toMap
  val blocks = cpg.namespaceBlock.l.groupBy(_.filename)
  var done = 0
  for (file <- cpg.file.l; dest <- wanted.get(file.name)) {
    val nodes = (file :: blocks.getOrElse(file.name, Nil).flatMap(_.ast.l))
      .filterNot(n => DroppedNodes.contains(n.label)).distinctBy(_.id())
    val ids = nodes.map(_.id()).toSet
    val sb = new StringBuilder(1 << 16)
    sb.append("{\"nodes\":[")
    var first = true
    for (n <- nodes) {
      if (!first) sb.append(',')
      first = false
      sb.append("{\"id\":").append(n.id()).append(",\"label\":").append(esc(n.label))
      prop(n, "CODE").foreach(v => sb.append(",\"CODE\":").append(esc(v.toString.take(400))))
      prop(n, "NAME").foreach(v => sb.append(",\"NAME\":").append(esc(v.toString.take(80))))
      prop(n, "LINE_NUMBER").foreach(v => sb.append(",\"LINE_NUMBER\":").append(v.toString))
      prop(n, "LINE_NUMBER_END").foreach(v => sb.append(",\"LINE_NUMBER_END\":").append(v.toString))
      sb.append('}')
    }
    sb.append("],\"edges\":[")
    first = true
    for (n <- nodes; e <- n.outE if !DroppedEdges.contains(e.label) && ids.contains(e.dst.id())) {
      if (!first) sb.append(',')
      first = false
      sb.append("{\"out\":").append(n.id()).append(",\"in\":").append(e.dst.id())
        .append(",\"label\":").append(esc(e.label)).append('}')
    }
    sb.append("]}")
    val d = Paths.get(dest)
    Files.createDirectories(d)
    Files.writeString(d.resolve("export.json"), sb.toString, StandardCharsets.UTF_8)
    done += 1
  }
  println(s"NODUS_EXPORTED $done/${wanted.size}")
}

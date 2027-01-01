import { createPortal } from "react-dom";

// The report as a plain page. It is hidden on screen and is all that prints. See results.css.
function PrintedReport({ blocks }) {
  return createPortal(
    <div className="printed-report" aria-hidden="true">
      {blocks.map((block, i) => {
        if (block.heading) {
          const Heading = `h${block.level}`;
          return <Heading key={i}>{block.heading}</Heading>;
        }
        if (block.quote) return <blockquote key={i}>"{block.quote}"</blockquote>;
        if (block.list) {
          return (
            <ul key={i}>
              {block.list.map((item, j) => (
                <li key={j}>{item}</li>
              ))}
            </ul>
          );
        }
        return <p key={i}>{block.text}</p>;
      })}
    </div>,
    document.body
  );
}

export default PrintedReport;

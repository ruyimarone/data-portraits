const resultBlock = document.getElementById('card-results');
const input = document.getElementById('query-box');
const status_line = document.getElementById('status-message');
const results_line = document.getElementById('results-message');

const wiki = document.getElementById('wiki-button');
const uni = document.getElementById('unicorn-button');
const code = document.getElementById('code-button');

const mobileWatcher = window.matchMedia('(max-width: 576px)');

const range = (start, stop, step) => Array.from({ length: (stop - start) / step + 1 }, (_, i) => start + i * step);

const THROTTLE_MS = 200;
const MIN_LENGTH = 50;
const MAX_LENGTH = 2500;

var request_seq = 0;
var request_last = 0;

if (mobileWatcher.matches) {
    // make the textarea more rectangular when on a small device
    // console.log("on mobile");
    input.rows = 10;
}

function save_link() {
    navigator.clipboard.writeText(location.href);
}

function clear_text() {
    input.value = "";
}

function encode_input() {
    return btoa(encodeURIComponent(input.value));
}

function decode_to_input(mark) {
    return decodeURIComponent(atob(mark));
}

// loaded in the prefill.js script
// prefill_data.forEach((prefill, idx) => {
//     document.createElement()

// });


function render_longest_matches(report) {
    const list_of_chains = report['chains'];
    const list_of_idxs = report['chain_idxs'];

    if (list_of_chains.length === 0) {
        resultBlock.replaceChildren();
        document.getElementById('echo').replaceChildren();
        return
    }

    const card_template = document.createElement('div');
    card_template.classList.add('card', 'm-3')
    const card_body = document.createElement('div');
    card_body.classList.add('card-body', 'text-center');
    card_template.appendChild(card_body)

    // take only the first 20 elements
    const card_divs = list_of_chains.slice(0, 20).map(elt =>
        {
            const c = card_template.cloneNode(true);
            c.children[0].replaceChildren(document.createTextNode(elt.join('')));
            return c;
        });
    resultBlock.replaceChildren(...card_divs);
}

function add_highlight(span, highlight_type) {
    span?.classList.add(highlight_type);
}

function remove_highlight(span, highlight_type) {
    span?.classList.remove(highlight_type);
}

function render_echo_box(report) {
    const echo_div = document.getElementById('echo');
    const letters = report['doc'].split('');

    const ranges = letters.map((_) => []);
    const sketch_width = report['width'];

    function mouse_enter_span(evt) {
        ranges[evt.target.getAttribute('data-idx')].forEach(range_idx =>
            {
                add_highlight(document.getElementById('span-'+range_idx), 'highlight-selected');
            });
    }

    function mouse_exit_span(evt) {
        ranges[evt.target.getAttribute('data-idx')].forEach(range_idx =>
            {
                remove_highlight(document.getElementById('span-'+range_idx), 'highlight-selected');
            });
    }

    function mouse_click_span(evt) {
        // console.log(evt.target);
        render_hashes(report['chains'][evt.target.dataset.chainIdx]);
    }

    console.log(letters.length);
    const start = performance.now()
    const spans = letters.map((character, idx) => {
        const s = document.createElement('span');

        s.id = 'span-' + idx;
        s.replaceChildren(document.createTextNode(character));
        s.setAttribute('data-idx', idx)
        s.addEventListener('mouseenter', mouse_enter_span);
        s.addEventListener('mouseleave', mouse_exit_span);
        s.addEventListener('click', mouse_click_span);

        return s;
    });
    // console.log("spans took", performance.now() - start);

    echo_div.replaceChildren(...spans);

    let chains = report['chain_idxs'];
    //turns a chain like [10, 20, 30] (width=10) into [10...40]
    //expands into a full set of indexes
    chains = chains.map(chain => range(chain[0], chain[chain.length - 1] + sketch_width - 1, 1));


    chains.forEach((chain, chain_idx) => {
        chain.forEach(ix_in_chain => {
            // chains are in sorted order
            // so if you assign in order of longest to shortest, and don't overwrite anything
            // ony the longest span gets highlighted
            if (ranges[ix_in_chain].length === 0) {
                ranges[ix_in_chain] = chain;
                spans[ix_in_chain].dataset.chainIdx = chain_idx;
            }

            add_highlight(spans[ix_in_chain], 'highlight-base');

        });
    });

    const longest_chain = chains[0];
    if (longest_chain) {
        longest_chain.forEach(range_idx => {
            remove_highlight(spans[range_idx], 'highlight-base');
            add_highlight(spans[range_idx], 'highlight-longest');
        });
    }
}

function render_hashes(substrings) {
    if (substrings == null) {
        return;
    }
    // console.log(substrings);
    //const hash_breakpoint = Math.floor(12 / (120 / width));

    const hash_row = document.getElementById('hash-row');
    hash_row.replaceChildren(...substrings.map(elt => {
        const col = document.createElement('div');
        col.classList.add('col-md-6', 'text-truncate');

        const hash_span = document.createElement('span');
        hash_span.classList.add('p-1', 'bg-success', 'text-light', 'font-monospace');
        hash_span.replaceChildren(document.createTextNode(elt));

        col.appendChild(hash_span)
        return col;
    }));
}

function render_update(report) {
    if (report['chains'].length == 0) {
        if (input.value.length >= MAX_LENGTH) {
            results_line.textContent = ' No results found.'
        } else {
            results_line.textContent = 'No results found, try adding more text.'
        }
    } else {
        results_line.textContent = '';
    }

    render_longest_matches(report);
    render_echo_box(report);
}

function handle_text_input() {

    history.replaceState({}, "", "#" + encode_input(input.value));

    if (input.value.length < MIN_LENGTH) {
        status_line.classList.add('mark')
        status_line.textContent = 'Too few characters.';
        return
    } else if (input.value.length >= MAX_LENGTH) {
        status_line.classList.add('mark')
        status_line.textContent = 'Input is too long!';
        input.value = input.value.substring(0, Math.floor(1.5 * MAX_LENGTH));
    } else {
        status_line.classList.remove('mark')
        status_line.textContent = '';
    }

    const xhr = new XMLHttpRequest();

    xhr.addEventListener('loadend', () => {
        const results = JSON.parse(xhr.response);
        //throtled_update(results);
        if (results['seq_id'] >= request_last) {
            render_update(results);
            request_last = results['seq_id'];
        } else {
            console.log(results['seq_id'] + " was returned out of order");
        }

    });

    xhr.open('POST', 'q');
    xhr.setRequestHeader("Accept", "application/json");
    xhr.setRequestHeader("Content-Type", "application/json");
    request_seq++;
    xhr.send(JSON.stringify({'document' : input.value, 'seq_id' : request_seq}));
}

//function share() {
    //const input_text = input.value;
//}

input.addEventListener('input', throttle(handle_text_input, THROTTLE_MS));

if(window.location.hash) {
    try {
        const encoded = window.location.hash.split('#')[1];
        if (encoded.length > 0) {
            input.value = decode_to_input(window.location.hash.split('#')[1]);
        }
    } catch {
        console.log("failed to parse hashmark to fillable text")
    }
}

function trigger_flow() {
    input.dispatchEvent(new Event('input'));
}

// flow the page from the first event
trigger_flow();

// populate the prefill event handlers
Object.keys(prefill_data).forEach(id => {
    const element = document.getElementById(id);
    if (element) {
        element.addEventListener('click', () => {
            console.log(id);
            input.value = prefill_data[id]['text'];
            document.getElementById('prefill-description').innerHTML = prefill_data[id]['description'];
            trigger_flow();
        });
    } else {
        console.log(`Skipping '${id}' because it was not part of the current layout.`);
    }
});

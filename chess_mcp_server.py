import io
import os
import re
from datetime import datetime, timezone
import chess.pgn
import requests
from chessdotcom import Client, get_player_game_archives, get_player_games_by_month
from mcp.server.mcpserver import MCPServer
from mcp.server.transport_security import TransportSecuritySettings

STOCKFISH_API_URL = "https://stockfish.online/api/s/v2.php"
Client.request_config["headers"]["User-Agent"] = "Chess-Analysis-MCP/1.0"

mcp = MCPServer("checkomato")


def _query_stockfish(fen: str, depth: int = 10) -> dict:
    """Query Stockfish Online API for a given FEN and depth."""
    try:
        response = requests.get(
            STOCKFISH_API_URL,
            params={"fen": fen, "depth": depth},
            timeout=30,
        )
        response.raise_for_status()
        return response.json()
    except (requests.RequestException, ValueError) as exc:
        return {"success": False, "error": str(exc)}


def _eval_to_cp(analysis: dict, perspective_white: bool) -> float | None:
    """Convert Stockfish evaluation/mate into centipawns from the player's perspective."""
    mate = analysis.get("mate")
    if mate is not None:
        cp = 10000.0 if mate > 0 else -10000.0
        return cp if perspective_white else -cp

    evaluation = analysis.get("evaluation")
    if evaluation is None:
        return None
    cp = float(evaluation) * 100.0
    return cp if perspective_white else -cp


def _classify_mistake(cp_loss: float) -> str | None:
    """Classify centipawn loss into inaccuracy, mistake, or blunder."""
    if cp_loss >= 200:
        return "blunder"
    if cp_loss >= 100:
        return "mistake"
    if cp_loss >= 50:
        return "inaccuracy"
    return None


def _game_phase(move_number: int) -> str:
    """Estimate game phase from full-move number."""
    if move_number <= 12:
        return "opening"
    if move_number <= 30:
        return "middlegame"
    return "endgame"


@mcp.tool()
def get_latest_games(username: str, limit: int = 5) -> list[dict]:
    """Fetch the latest Chess.com games for a player, including PGN and final FEN."""
    archives_resp = get_player_game_archives(username)
    archives = archives_resp.json.get("archives", [])

    games = []
    for archive_url in reversed(archives):
        parts = archive_url.rstrip("/").split("/")
        year, month = parts[-2], parts[-1]
        month_resp = get_player_games_by_month(username, year=year, month=month)
        month_games = month_resp.json.get("games", [])

        for g in reversed(month_games):
            end_time = datetime.fromtimestamp(g["end_time"], tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
            games.append({
                "end_time": end_time,
                "url": g.get("url", ""),
                "time_class": g.get("time_class", ""),
                "time_control": g.get("time_control", ""),
                "white": g["white"],
                "black": g["black"],
                "fen": g.get("fen", ""),
                "pgn": g.get("pgn", ""),
            })
            if len(games) >= limit:
                return games
    return games


@mcp.tool()
def analyze_position(fen: str, depth: int = 12) -> dict:
    """Analyze a single chess position (FEN) using the Stockfish Online API."""
    return _query_stockfish(fen, depth=depth)


@mcp.tool()
def analyze_game_in_depth(
    pgn: str,
    player_username: str,
    depth: int = 10,
    max_moves: int = 40,
) -> dict:
    """Analyze a player's moves in a PGN using Stockfish to find inaccuracies, mistakes, and blunders."""
    game = chess.pgn.read_game(io.StringIO(pgn))
    if game is None:
        return {"error": "Could not parse PGN"}

    white_name = game.headers.get("White", "").lower()
    black_name = game.headers.get("Black", "").lower()
    target = player_username.lower()

    if target == white_name:
        player_color = chess.WHITE
    elif target == black_name:
        player_color = chess.BLACK
    else:
        return {"error": f"Player '{player_username}' not found in PGN headers ({white_name} vs {black_name})"}

    board = game.board()
    mistakes = []
    analyzed_moves = 0

    for move in game.mainline_moves():
        if analyzed_moves >= max_moves:
            break

        is_player_turn = board.turn == player_color
        move_number = board.fullmove_number

        if is_player_turn:
            fen_before = board.fen()
            san_move = board.san(move)
            board.push(move)
            fen_after = board.fen()

            eval_before = _query_stockfish(fen_before, depth=depth)
            eval_after = _query_stockfish(fen_after, depth=depth)

            cp_before = _eval_to_cp(eval_before, player_color == chess.WHITE)
            cp_after = _eval_to_cp(eval_after, player_color == chess.WHITE)

            if cp_before is not None and cp_after is not None:
                cp_loss = max(0.0, cp_before - cp_after)
                severity = _classify_mistake(cp_loss)
                if severity:
                    mistakes.append({
                        "move_number": move_number,
                        "phase": _game_phase(move_number),
                        "played_move": san_move,
                        "best_move": eval_before.get("bestmove", ""),
                        "severity": severity,
                        "cp_loss": round(cp_loss, 1),
                        "eval_before": eval_before.get("evaluation"),
                        "eval_after": eval_after.get("evaluation"),
                    })
            analyzed_moves += 1
        else:
            board.push(move)

    return {
        "player": player_username,
        "color": "white" if player_color == chess.WHITE else "black",
        "analyzed_moves": analyzed_moves,
        "mistakes_count": len(mistakes),
        "mistakes": mistakes,
    }


@mcp.tool()
def analyze_player_habits(username: str, limit: int = 5, depth: int = 10) -> dict:
    """Analyze a player's latest games to summarize recurring mistakes and habits by game phase."""
    games = get_latest_games(username, limit=limit)
    phase_counts = {"opening": 0, "middlegame": 0, "endgame": 0}
    severity_counts = {"inaccuracy": 0, "mistake": 0, "blunder": 0}
    all_mistakes = []
    game_summaries = []

    for g in games:
        pgn = g.get("pgn", "")
        if not pgn:
            continue
        report = analyze_game_in_depth(pgn, player_username=username, depth=depth, max_moves=35)
        if "error" in report:
            continue

        for m in report["mistakes"]:
            phase_counts[m["phase"]] += 1
            severity_counts[m["severity"]] += 1
            all_mistakes.append({"game_url": g["url"], **m})

        game_summaries.append({
            "url": g["url"],
            "end_time": g["end_time"],
            "time_class": g["time_class"],
            "color": report["color"],
            "mistakes_count": report["mistakes_count"],
        })

    worst_mistakes = sorted(all_mistakes, key=lambda x: x["cp_loss"], reverse=True)[:10]

    return {
        "username": username,
        "games_analyzed": len(game_summaries),
        "severity_counts": severity_counts,
        "phase_counts": phase_counts,
        "worst_mistakes": worst_mistakes,
        "games": game_summaries,
    }


@mcp.tool()
def compare_moves(fen: str, moves: list[str], depth: int = 12) -> dict:
    """Compare candidate moves (SAN or UCI) from a FEN position using Stockfish."""
    try:
        board = chess.Board(fen)
    except ValueError as exc:
        return {"error": f"Invalid FEN: {exc}"}

    perspective_white = board.turn == chess.WHITE
    results = []

    for move_str in moves:
        test_board = board.copy()
        try:
            try:
                move = test_board.parse_san(move_str)
            except ValueError:
                move = test_board.parse_uci(move_str)
        except ValueError:
            results.append({"move": move_str, "error": "Illegal or unparseable move"})
            continue

        san = test_board.san(move)
        test_board.push(move)
        eval_after = _query_stockfish(test_board.fen(), depth=depth)
        cp = _eval_to_cp(eval_after, perspective_white)
        results.append({
            "move": san,
            "uci": move.uci(),
            "cp_from_mover_perspective": round(cp, 1) if cp is not None else None,
            "evaluation": eval_after.get("evaluation"),
            "mate": eval_after.get("mate"),
            "best_reply": eval_after.get("bestmove", ""),
        })

    valid = [r for r in results if r.get("cp_from_mover_perspective") is not None]
    invalid = [r for r in results if r.get("cp_from_mover_perspective") is None]
    valid.sort(key=lambda r: r["cp_from_mover_perspective"], reverse=True)

    return {
        "fen": fen,
        "turn": "white" if perspective_white else "black",
        "ranked_moves": valid + invalid,
    }


@mcp.tool()
def suggest_move_improvements(
    pgn: str,
    player_username: str,
    min_cp_loss: float = 50.0,
    depth: int = 10,
    max_moves: int = 40,
) -> dict:
    """Show moves a player could have improved, with the best move and engine continuation."""
    game = chess.pgn.read_game(io.StringIO(pgn))
    if game is None:
        return {"error": "Could not parse PGN"}

    white_name = game.headers.get("White", "").lower()
    black_name = game.headers.get("Black", "").lower()
    target = player_username.lower()

    if target == white_name:
        player_color = chess.WHITE
    elif target == black_name:
        player_color = chess.BLACK
    else:
        return {"error": f"Player '{player_username}' not found in PGN headers ({white_name} vs {black_name})"}

    board = game.board()
    improvements = []
    analyzed_moves = 0

    for move in game.mainline_moves():
        if analyzed_moves >= max_moves:
            break

        if board.turn == player_color:
            move_number = board.fullmove_number
            fen_before = board.fen()
            played_san = board.san(move)
            board.push(move)
            fen_after = board.fen()

            eval_before = _query_stockfish(fen_before, depth=depth)
            eval_after = _query_stockfish(fen_after, depth=depth)
            cp_before = _eval_to_cp(eval_before, player_color == chess.WHITE)
            cp_after = _eval_to_cp(eval_after, player_color == chess.WHITE)

            if cp_before is not None and cp_after is not None:
                cp_loss = max(0.0, cp_before - cp_after)
                if cp_loss >= min_cp_loss:
                    improvements.append({
                        "move_number": move_number,
                        "phase": _game_phase(move_number),
                        "played_move": played_san,
                        "best_move": eval_before.get("bestmove", ""),
                        "continuation": eval_before.get("continuation", ""),
                        "cp_loss": round(cp_loss, 1),
                        "severity": _classify_mistake(cp_loss),
                    })
            analyzed_moves += 1
        else:
            board.push(move)

    improvements.sort(key=lambda x: x["cp_loss"], reverse=True)
    return {
        "player": player_username,
        "color": "white" if player_color == chess.WHITE else "black",
        "analyzed_moves": analyzed_moves,
        "improvable_moves_count": len(improvements),
        "improvements": improvements,
    }


@mcp.tool()
def get_opening_stats(username: str, limit: int = 20) -> dict:
    """Summarize a player's most-played openings and win/draw/loss record."""
    games = get_latest_games(username, limit=limit)
    target = username.lower()
    openings: dict[str, dict] = {}

    for g in games:
        pgn = g.get("pgn", "")
        game = chess.pgn.read_game(io.StringIO(pgn)) if pgn else None
        headers = game.headers if game else {}
        eco = headers.get("ECO", "Unknown")
        opening_name = headers.get("Opening") or headers.get("ECOUrl", "").rstrip("/").split("/")[-1].replace("-", " ") or eco

        white_info = g.get("white", {})
        black_info = g.get("black", {})
        is_white = white_info.get("username", "").lower() == target
        player_result = (white_info if is_white else black_info).get("result", "")

        bucket = openings.setdefault(opening_name, {
            "opening": opening_name,
            "eco": eco,
            "games": 0,
            "wins": 0,
            "draws": 0,
            "losses": 0,
        })
        bucket["games"] += 1
        if player_result == "win":
            bucket["wins"] += 1
        elif player_result in {"agreed", "repetition", "stalemate", "insufficient", "50move", "timevsinsufficient"}:
            bucket["draws"] += 1
        else:
            bucket["losses"] += 1

    ranked = sorted(openings.values(), key=lambda x: x["games"], reverse=True)
    return {
        "username": username,
        "games_analyzed": len(games),
        "openings": ranked,
    }


@mcp.tool()
def get_time_control_stats(username: str, limit: int = 20) -> dict:
    """Break down a player's win/draw/loss record by time control and color."""
    games = get_latest_games(username, limit=limit)
    target = username.lower()
    by_time_class: dict[str, dict] = {}
    by_color = {
        "white": {"games": 0, "wins": 0, "draws": 0, "losses": 0},
        "black": {"games": 0, "wins": 0, "draws": 0, "losses": 0},
    }

    draw_results = {"agreed", "repetition", "stalemate", "insufficient", "50move", "timevsinsufficient"}

    for g in games:
        time_class = g.get("time_class", "unknown")
        white_info = g.get("white", {})
        black_info = g.get("black", {})
        is_white = white_info.get("username", "").lower() == target
        color = "white" if is_white else "black"
        player_result = (white_info if is_white else black_info).get("result", "")

        tc_bucket = by_time_class.setdefault(time_class, {"games": 0, "wins": 0, "draws": 0, "losses": 0})
        for bucket in (tc_bucket, by_color[color]):
            bucket["games"] += 1
            if player_result == "win":
                bucket["wins"] += 1
            elif player_result in draw_results:
                bucket["draws"] += 1
            else:
                bucket["losses"] += 1

    return {
        "username": username,
        "games_analyzed": len(games),
        "by_time_control": by_time_class,
        "by_color": by_color,
    }


@mcp.tool()
def search_games(
    username: str,
    color: str | None = None,
    result: str | None = None,
    opening: str | None = None,
    time_class: str | None = None,
    limit: int = 20,
) -> list[dict]:
    """Filter recent Chess.com games by color ('white'/'black'), result ('win'/'loss'/'draw'), opening, or time_class."""
    games = get_latest_games(username, limit=limit)
    target = username.lower()
    draw_results = {"agreed", "repetition", "stalemate", "insufficient", "50move", "timevsinsufficient"}
    matches = []

    for g in games:
        white_info = g.get("white", {})
        black_info = g.get("black", {})
        is_white = white_info.get("username", "").lower() == target
        player_color = "white" if is_white else "black"

        if color and player_color != color.lower():
            continue
        if time_class and g.get("time_class", "").lower() != time_class.lower():
            continue

        raw_result = (white_info if is_white else black_info).get("result", "")
        norm_result = "win" if raw_result == "win" else ("draw" if raw_result in draw_results else "loss")
        if result and norm_result != result.lower():
            continue

        pgn = g.get("pgn", "")
        game = chess.pgn.read_game(io.StringIO(pgn)) if pgn else None
        headers = game.headers if game else {}
        opening_name = headers.get("Opening") or headers.get("ECOUrl", "").rstrip("/").split("/")[-1].replace("-", " ") or headers.get("ECO", "")
        if opening and opening.lower() not in opening_name.lower():
            continue

        matches.append({
            "end_time": g["end_time"],
            "url": g["url"],
            "time_class": g["time_class"],
            "color": player_color,
            "result": norm_result,
            "raw_result": raw_result,
            "opening": opening_name,
            "pgn": pgn,
        })

    return matches


@mcp.tool()
def get_rating_progression(username: str, limit: int = 30) -> dict:
    """Track rating progression, peak/low ratings, and streaks per time control."""
    games = get_latest_games(username, limit=limit)
    target = username.lower()
    by_tc: dict[str, list[dict]] = {}

    for g in reversed(games):
        tc = g.get("time_class", "unknown")
        white_info = g.get("white", {})
        black_info = g.get("black", {})
        is_white = white_info.get("username", "").lower() == target
        info = white_info if is_white else black_info
        rating = info.get("rating")
        if rating is None:
            continue
        by_tc.setdefault(tc, []).append({
            "end_time": g["end_time"],
            "rating": rating,
            "result": info.get("result", ""),
        })

    summary = {}
    for tc, entries in by_tc.items():
        ratings = [e["rating"] for e in entries]
        summary[tc] = {
            "games": len(entries),
            "start_rating": ratings[0],
            "current_rating": ratings[-1],
            "net_change": ratings[-1] - ratings[0],
            "peak_rating": max(ratings),
            "low_rating": min(ratings),
            "history": entries,
        }

    return {"username": username, "games_analyzed": len(games), "by_time_control": summary}


@mcp.tool()
def get_time_management_stats(username: str, limit: int = 20) -> dict:
    """Parse [%clk ...] timestamps from PGNs to analyze time usage and flag/time-trouble losses."""
    games = get_latest_games(username, limit=limit)
    target = username.lower()
    clk_re = re.compile(r"\[%clk\s+(\d+):(\d+):(\d+(?:\.\d+)?)\]")

    timeout_losses = 0
    games_with_clocks = 0
    low_clock_games = 0
    total_final_clock_sec = 0.0

    for g in games:
        pgn = g.get("pgn", "")
        if not pgn:
            continue
        white_info = g.get("white", {})
        black_info = g.get("black", {})
        is_white = white_info.get("username", "").lower() == target
        raw_result = (white_info if is_white else black_info).get("result", "")
        if raw_result == "timeout":
            timeout_losses += 1

        game = chess.pgn.read_game(io.StringIO(pgn))
        if not game:
            continue

        player_color = chess.WHITE if is_white else chess.BLACK
        node = game
        player_clocks = []
        while node.variations:
            next_node = node.variation(0)
            if node.turn() == player_color:
                m = clk_re.search(next_node.comment or "")
                if m:
                    secs = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))
                    player_clocks.append(secs)
            node = next_node

        if player_clocks:
            games_with_clocks += 1
            final_clk = player_clocks[-1]
            total_final_clock_sec += final_clk
            if final_clk <= 15.0:
                low_clock_games += 1

    avg_final = round(total_final_clock_sec / games_with_clocks, 1) if games_with_clocks else None
    return {
        "username": username,
        "games_analyzed": len(games),
        "games_with_clock_data": games_with_clocks,
        "timeout_losses": timeout_losses,
        "games_ending_under_15s": low_clock_games,
        "avg_final_clock_seconds": avg_final,
    }


@mcp.tool()
def get_accuracy_summary(username: str, limit: int = 20) -> dict:
    """Summarize Chess.com accuracy scores (when available) by color and time control."""
    archives_resp = get_player_game_archives(username)
    archives = archives_resp.json.get("archives", [])
    target = username.lower()

    white_accs, black_accs = [], []
    by_tc: dict[str, list[float]] = {}
    scanned = 0

    for archive_url in reversed(archives):
        parts = archive_url.rstrip("/").split("/")
        year, month = parts[-2], parts[-1]
        month_games = get_player_games_by_month(username, year=year, month=month).json.get("games", [])
        for g in reversed(month_games):
            scanned += 1
            accs = g.get("accuracies")
            if accs:
                is_white = g["white"].get("username", "").lower() == target
                acc = accs.get("white" if is_white else "black")
                if acc is not None:
                    (white_accs if is_white else black_accs).append(acc)
                    by_tc.setdefault(g.get("time_class", "unknown"), []).append(acc)
            if scanned >= limit:
                break
        if scanned >= limit:
            break

    def _avg(vals: list[float]) -> float | None:
        return round(sum(vals) / len(vals), 2) if vals else None

    return {
        "username": username,
        "games_scanned": scanned,
        "games_with_accuracy": len(white_accs) + len(black_accs),
        "avg_accuracy_white": _avg(white_accs),
        "avg_accuracy_black": _avg(black_accs),
        "avg_by_time_control": {tc: _avg(vals) for tc, vals in by_tc.items()},
    }


@mcp.tool()
def find_critical_moments(
    pgn: str,
    depth: int = 10,
    max_moves: int = 60,
    min_swing_cp: float = 100.0,
) -> dict:
    """Scan both sides' moves in a PGN to find the biggest evaluation swings (turning points)."""
    game = chess.pgn.read_game(io.StringIO(pgn))
    if game is None:
        return {"error": "Could not parse PGN"}

    board = game.board()
    prev_cp = None
    moments = []
    plies = 0

    for move in game.mainline_moves():
        if plies >= max_moves:
            break
        mover = "white" if board.turn == chess.WHITE else "black"
        move_number = board.fullmove_number
        san = board.san(move)
        board.push(move)
        eval_data = _query_stockfish(board.fen(), depth=depth)
        cp_white = _eval_to_cp(eval_data, perspective_white=True)

        if cp_white is not None and prev_cp is not None:
            swing = cp_white - prev_cp
            if abs(swing) >= min_swing_cp:
                moments.append({
                    "move_number": move_number,
                    "side": mover,
                    "move": san,
                    "eval_before_white_cp": round(prev_cp, 1),
                    "eval_after_white_cp": round(cp_white, 1),
                    "swing_white_cp": round(swing, 1),
                })
        if cp_white is not None:
            prev_cp = cp_white
        plies += 1

    moments.sort(key=lambda m: abs(m["swing_white_cp"]), reverse=True)
    return {"plies_analyzed": plies, "critical_moments": moments}


@mcp.tool()
def find_missed_mates(
    pgn: str,
    player_username: str,
    depth: int = 10,
    max_moves: int = 50,
) -> dict:
    """Flag positions where Stockfish found a forced mate that the player missed."""
    game = chess.pgn.read_game(io.StringIO(pgn))
    if game is None:
        return {"error": "Could not parse PGN"}

    white_name = game.headers.get("White", "").lower()
    black_name = game.headers.get("Black", "").lower()
    target = player_username.lower()

    if target == white_name:
        player_color = chess.WHITE
    elif target == black_name:
        player_color = chess.BLACK
    else:
        return {"error": f"Player '{player_username}' not found in PGN headers ({white_name} vs {black_name})"}

    board = game.board()
    missed = []
    analyzed = 0

    for move in game.mainline_moves():
        if analyzed >= max_moves:
            break
        if board.turn == player_color:
            move_number = board.fullmove_number
            played_san = board.san(move)
            eval_before = _query_stockfish(board.fen(), depth=depth)
            board.push(move)
            eval_after = _query_stockfish(board.fen(), depth=depth)

            mate_before = eval_before.get("mate")
            is_winning_mate = (mate_before is not None) and (
                (player_color == chess.WHITE and mate_before > 0)
                or (player_color == chess.BLACK and mate_before < 0)
            )
            if is_winning_mate and eval_after.get("mate") is None:
                missed.append({
                    "move_number": move_number,
                    "played_move": played_san,
                    "mate_in": abs(mate_before),
                    "best_move": eval_before.get("bestmove", ""),
                    "continuation": eval_before.get("continuation", ""),
                })
            analyzed += 1
        else:
            board.push(move)

    return {"player": player_username, "missed_mates_count": len(missed), "missed_mates": missed}


@mcp.tool()
def analyze_endgame_conversion(
    pgn: str,
    player_username: str,
    depth: int = 10,
    start_move: int = 30,
    max_moves: int = 30,
) -> dict:
    """Analyze endgame moves (from start_move onward) to check advantage conversion and mistakes."""
    game = chess.pgn.read_game(io.StringIO(pgn))
    if game is None:
        return {"error": "Could not parse PGN"}

    white_name = game.headers.get("White", "").lower()
    black_name = game.headers.get("Black", "").lower()
    target = player_username.lower()

    if target == white_name:
        player_color = chess.WHITE
    elif target == black_name:
        player_color = chess.BLACK
    else:
        return {"error": f"Player '{player_username}' not found in PGN headers ({white_name} vs {black_name})"}

    board = game.board()
    mistakes = []
    analyzed = 0

    for move in game.mainline_moves():
        if analyzed >= max_moves:
            break
        if board.fullmove_number >= start_move and board.turn == player_color:
            move_number = board.fullmove_number
            played_san = board.san(move)
            eval_before = _query_stockfish(board.fen(), depth=depth)
            board.push(move)
            eval_after = _query_stockfish(board.fen(), depth=depth)

            cp_before = _eval_to_cp(eval_before, player_color == chess.WHITE)
            cp_after = _eval_to_cp(eval_after, player_color == chess.WHITE)
            if cp_before is not None and cp_after is not None:
                cp_loss = max(0.0, cp_before - cp_after)
                severity = _classify_mistake(cp_loss)
                if severity:
                    mistakes.append({
                        "move_number": move_number,
                        "played_move": played_san,
                        "best_move": eval_before.get("bestmove", ""),
                        "cp_loss": round(cp_loss, 1),
                        "severity": severity,
                    })
            analyzed += 1
        else:
            board.push(move)

    return {
        "player": player_username,
        "endgame_moves_analyzed": analyzed,
        "endgame_mistakes_count": len(mistakes),
        "endgame_mistakes": mistakes,
    }


if __name__ == "__main__":
    transport = os.environ.get("MCP_TRANSPORT", "streamable-http")
    if transport == "stdio":
        mcp.run(transport="stdio")
    else:
        import uvicorn
        from starlette.requests import Request
        from starlette.responses import HTMLResponse

        host = os.environ.get("HOST", "0.0.0.0")
        port = int(os.environ.get("PORT", "8000"))
        app = mcp.streamable_http_app(
            transport_security=TransportSecuritySettings(
                enable_dns_rebinding_protection=True,
                allowed_hosts=["checkomato.onrender.com", "localhost:*", "127.0.0.1:*"],
            ),
        )

        async def home(request: Request) -> HTMLResponse:
            base = str(request.base_url).rstrip("/")
            mcp_url = f"{base}/mcp"
            html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Checkomato MCP Server</title>
  <style>
    body {{ font-family: system-ui, -apple-system, sans-serif; max-width: 820px; margin: 48px auto; padding: 0 20px; line-height: 1.6; color: #1f2937; background: #f9fafb; }}
    h1 {{ margin-bottom: 6px; }}
    .card {{ background: #fff; border: 1px solid #e5e7eb; border-radius: 10px; padding: 20px; margin: 20px 0; }}
    code {{ background: #f3f4f6; padding: 3px 7px; border-radius: 5px; font-size: 0.95em; }}
    ul {{ padding-left: 20px; }}
    li {{ margin: 6px 0; }}
  </style>
</head>
<body>
  <h1>Checkomato MCP Server</h1>
  <p>A Model Context Protocol (MCP) server for analyzing Chess.com games, player habits, and positions using Stockfish.</p>

  <div class="card">
    <h2>MCP Endpoint</h2>
    <p>Connect your MCP client (Streamable HTTP) to:</p>
    <p><code>{mcp_url}</code></p>
  </div>

  <div class="card">
    <h2>Included Tools</h2>
    <ul>
      <li><code>get_latest_games</code> &mdash; Fetch recent Chess.com games with PGN and final FEN.</li>
      <li><code>search_games</code> &mdash; Filter games by color, result, opening, or time control.</li>
      <li><code>analyze_position</code> &mdash; Evaluate any FEN position with Stockfish.</li>
      <li><code>compare_moves</code> &mdash; Rank candidate moves from a FEN position.</li>
      <li><code>analyze_game_in_depth</code> &mdash; Find inaccuracies, mistakes, and blunders in a PGN.</li>
      <li><code>suggest_move_improvements</code> &mdash; Show improvable moves with best move and continuation.</li>
      <li><code>find_critical_moments</code> &mdash; Pinpoint the biggest evaluation swings in a game.</li>
      <li><code>find_missed_mates</code> &mdash; Flag forced mates that were missed.</li>
      <li><code>analyze_endgame_conversion</code> &mdash; Evaluate endgame accuracy and conversion.</li>
      <li><code>analyze_player_habits</code> &mdash; Summarize recurring mistakes by game phase.</li>
      <li><code>get_opening_stats</code> &mdash; Win/draw/loss breakdown by opening and ECO.</li>
      <li><code>get_time_control_stats</code> &mdash; Performance breakdown by time control and color.</li>
      <li><code>get_rating_progression</code> &mdash; Track rating history, peaks, and net change.</li>
      <li><code>get_time_management_stats</code> &mdash; Analyze clock usage and time-trouble losses.</li>
      <li><code>get_accuracy_summary</code> &mdash; Summarize Chess.com accuracy scores.</li>
    </ul>
  </div>
</body>
</html>"""
            return HTMLResponse(html)

        app.add_route("/", home, methods=["GET"])
        uvicorn.run(app, host=host, port=port)

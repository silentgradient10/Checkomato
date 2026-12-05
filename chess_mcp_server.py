import io
import os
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


if __name__ == "__main__":
    transport = os.environ.get("MCP_TRANSPORT", "streamable-http")
    if transport == "stdio":
        mcp.run(transport="stdio")
    else:
        import uvicorn

        host = os.environ.get("HOST", "0.0.0.0")
        port = int(os.environ.get("PORT", "8000"))
        app = mcp.streamable_http_app(
            transport_security=TransportSecuritySettings(
                enable_dns_rebinding_protection=True,
                allowed_hosts=["checkomato.onrender.com", "localhost:*", "127.0.0.1:*"],
            ),
        )
        uvicorn.run(app, host=host, port=port)

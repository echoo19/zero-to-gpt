import os
import random
import threading

import chess
import torch
import webview

from play_chess import load, pick_move

LEVELS = {
    1: dict(temperature=1.15, top_k=18, tries=6),
    2: dict(temperature=0.55, top_k=7, tries=8),
    3: dict(temperature=0.18, top_k=3, tries=10),
}

TYPE = {chess.PAWN: 'p', chess.KNIGHT: 'n', chess.BISHOP: 'b',
        chess.ROOK: 'r', chess.QUEEN: 'q', chess.KING: 'k'}


def detail(board, move):
    frm = chess.square_name(move.from_square)
    to = chess.square_name(move.to_square)

    captured = None
    if board.is_en_passant(move):
        captured = chess.square_name(chess.square(chess.square_file(move.to_square),
                                                  chess.square_rank(move.from_square)))
    elif board.piece_at(move.to_square):
        captured = to

    rook = None
    if board.is_castling(move):
        rank = chess.square_rank(move.from_square)
        if chess.square_file(move.to_square) > chess.square_file(move.from_square):
            rook = [chess.square_name(chess.square(7, rank)),
                    chess.square_name(chess.square(5, rank))]
        else:
            rook = [chess.square_name(chess.square(0, rank)),
                    chess.square_name(chess.square(3, rank))]

    promo = TYPE[move.promotion] if move.promotion else None
    return {'from': frm, 'to': to, 'captured': captured, 'rook': rook, 'promo': promo}


class Api:

    def __init__(self, model_name):
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.model, self.stoi, self.itos, self.cfg = load(model_name, self.device)
        self.lock = threading.Lock()
        self.board = chess.Board()
        self.pgn = ';'
        self.level = LEVELS[2]
        self.ids = {}
        self.uid = 0

    def _snapshot(self):
        self.ids = {}
        self.uid = 0
        out = []
        for sq, piece in self.board.piece_map().items():
            self.uid += 1
            out.append({'id': self.uid, 'type': TYPE[piece.piece_type],
                        'color': 'w' if piece.color else 'b',
                        'square': chess.square_name(sq)})
        return out

    def _record(self, san):
        sep = '' if self.pgn.endswith(';') else ' '
        if self.board.turn == chess.WHITE:
            self.pgn += f"{sep}{self.board.fullmove_number}.{san}"
        else:
            self.pgn += f"{sep}{san}"

    def _over(self):
        return self.board.is_game_over()

    def start(self, level):
        with self.lock:
            self.board = chess.Board()
            self.pgn = ';'
            self.level = LEVELS.get(int(level), LEVELS[2])
            return {'pieces': self._snapshot(), 'over': False}

    def legal(self, square):
        with self.lock:
            try:
                origin = chess.parse_square(square)
            except ValueError:
                return []
            return [chess.square_name(m.to_square)
                    for m in self.board.legal_moves if m.from_square == origin]

    def move(self, frm, to):
        with self.lock:
            try:
                origin = chess.parse_square(frm)
                target = chess.parse_square(to)
            except ValueError:
                return {'ok': False}

            move = chess.Move(origin, target)
            if move not in self.board.legal_moves:
                promoted = chess.Move(origin, target, promotion=chess.QUEEN)
                if promoted in self.board.legal_moves:
                    move = promoted
                else:
                    return {'ok': False}

            info = detail(self.board, move)
            san = self.board.san(move)
            self._record(san)
            self.board.push(move)

            if self._over():
                return {'ok': True, 'player': info, 'model': None, 'over': True}

            reply, rsan, _ = pick_move(self.model, self.stoi, self.itos, self.cfg,
                                       self.device, self.board, self.pgn,
                                       self.level['temperature'], self.level['top_k'],
                                       self.level['tries'])
            if rsan is None:
                rsan = self.board.san(reply)
            rinfo = detail(self.board, reply)
            self._record(rsan)
            self.board.push(reply)

            return {'ok': True, 'player': info, 'model': rinfo, 'over': self._over()}


def main():
    name = os.environ.get('CHESS_MODEL', 'chess2')
    here = os.path.dirname(os.path.abspath(__file__))
    api = Api(name)
    webview.create_window('blindfold', os.path.join(here, 'ui.html'), js_api=api,
                          width=560, height=712, resizable=False,
                          background_color='#0a0a0a')
    webview.start()


if __name__ == '__main__':
    main()
